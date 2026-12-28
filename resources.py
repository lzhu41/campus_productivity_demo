"""What this machine is made of, read from the system itself for the platform strip."""
import platform
import re
import subprocess
import shutil
import socket
from functools import lru_cache
from pathlib import Path

import monitor


def clean(name):
    for noise in ("(R)", "(TM)", "(r)", "(tm)"):
        name = name.replace(noise, "")
    name = re.sub(r"^\d+\w\w Gen ", "", " ".join(name.split())).removeprefix("Intel ").removesuffix(" CPU")
    name = name.split(" @ ")[0].removesuffix(" (dGPU)").removesuffix(" (iGPU)").removesuffix(" Graphics")
    if "0xe223" in name:  # the driver reports only the PCI id of this card
        return "Arc Pro B70"
    return "Intel Graphics" if name == "Graphics" else name


def field(text, key, separator=":"):
    """Value of the first `key<separator>value` line."""
    for line in text.splitlines():
        name, found, value = line.partition(separator)
        if found and name.strip() == key:
            return value.strip().strip('"')
    return ""


def read(path):
    try:
        return Path(path).read_text("utf-8", errors="replace")
    except OSError:
        return ""


def cores():
    try:
        groups = monitor.topology()
    except (OSError, ValueError):
        return {}
    counts = {}
    for kind, _ in groups:
        counts[kind] = counts.get(kind, 0)+1
    return dict(cores=counts, threads=sum(len(ids) for _, ids in groups))


def accelerators(core=None):
    """(GPUs, NPU name) as OpenVINO sees them; identical GPUs are counted together."""
    try:
        if core is None:
            import openvino as ov
            core = ov.Core()
        gpus, npu = {}, None
        for device in core.available_devices:
            if device == "NPU":
                npu = clean(str(core.get_property(device, "FULL_DEVICE_NAME")))
            if not device.startswith("GPU"):
                continue
            integrated = "INTEGRATED" in str(core.get_property(device, "DEVICE_TYPE")).upper()
            memory = None if integrated else round(int(core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE"))/2**30, 1)
            key = (clean(str(core.get_property(device, "FULL_DEVICE_NAME"))), integrated, memory)
            gpus[key] = gpus.get(key, 0)+1
    except (ImportError, RuntimeError, ValueError):
        return [], None
    rows = [dict(name=name, integrated=integrated, memory_gb=memory, count=count)
            for (name, integrated, memory), count in gpus.items()]
    return sorted(rows, key=lambda row: not row["integrated"]), npu


# Published figures by PCI device id: memory in GB and its bandwidth in GB/s. The system does not
# tell the bandwidth, and OpenVINO reports less than the memory that is fitted.
CARDS = {"0xe223": (32, 608), "0xe211": (24, 456)}  # Arc Pro B70, B60


def dram_gbs(udev):
    """Theoretical bandwidth of the installed memory, read and write together: the sum of each
    module's (or package's) data width times its configured speed. udev publishes the firmware
    tables to every user."""
    found = {}
    for slot, key, value in re.findall(r"MEMORY_DEVICE_(\d+)_(DATA_WIDTH|CONFIGURED_SPEED_MTS)=(\d+)", udev):
        found.setdefault(slot, {})[key] = int(value)
    total = sum(d.get("DATA_WIDTH", 0)/8*d.get("CONFIGURED_SPEED_MTS", 0) for d in found.values())
    return round(total/1000, 1) or None


def limits(sysfs=Path("/sys"), udev=None):
    """What the figures of the load charts can reach at most, where the machine says."""
    number = lambda path: int(read(path).strip() or 0) or None
    result, clocks = {}, {}
    try:
        for kind, ids in monitor.topology():  # the highest clock any core of the kind can reach
            for i in ids:
                khz = number(sysfs/f"devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq")
                if khz:
                    clocks[kind] = max(clocks.get(kind, 0), khz//1000)
    except (OSError, ValueError):
        pass
    if clocks:
        result["cpu_mhz"] = clocks
    if udev is None:
        try:
            udev = subprocess.run(["udevadm", "info", "-p", "/sys/class/dmi/id"], capture_output=True,
                                  text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            udev = ""
    result["dram_gbs"] = dram_gbs(udev)
    for card in sorted((sysfs/"class"/"drm").glob("card*")):
        device = card/"device"
        if not re.fullmatch(r"card\d+", card.name) or not device.exists():
            continue
        hw = "igpu" if device.resolve().name.startswith("0000:00:") else "dgpu"
        clock = number(card/"gt_max_freq_mhz") or number(device/"tile0/gt0/freq0/max_freq")  # i915, xe
        if clock:
            result[hw+"_mhz"] = max(result.get(hw+"_mhz", 0), clock)
        if hw == "dgpu" and read(device/"device").strip() in CARDS:
            result["dgpu_gb"], result["dgpu_gbs"] = CARDS[read(device/"device").strip()]
    for npu in (sysfs/"class"/"accel").glob("accel*/device/npu_max_frequency_mhz"):
        result["npu_mhz"] = number(npu)
    return {key: value for key, value in result.items() if value}


@lru_cache(maxsize=1)
def hardware():
    total = field(read("/proc/meminfo"), "MemTotal").split()
    gpus, npu = accelerators()
    known = limits()
    gpus = [dict(gpu, memory_gb=known["dgpu_gb"]) if not gpu["integrated"] and "dgpu_gb" in known else gpu
            for gpu in gpus]
    return dict(cpu=clean(field(read("/proc/cpuinfo"), "model name")), **cores(),
                memory_gb=round(int(total[0])/2**20, 1) if total else None, gpus=gpus, npu=npu,
                os=field(read("/etc/os-release"), "PRETTY_NAME", "="), kernel=platform.release(), limits=known)


def release():
    """Written next to the code when a release is made: "<commit> <date>"."""
    return read(Path(__file__).resolve().parent/"VERSION").split(" ")[0].strip() or "dev"


def address():
    """This machine's IP on the network of its default route; nothing is sent to find it."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
    except OSError:
        return None


def direct(host, port):
    """How another computer reaches this page; `open` is false while it only listens locally."""
    ip = address()
    return dict(ip=ip, open=bool(ip) and not host.startswith("127."), port=port)


def detect(folder="."):
    disk = shutil.disk_usage(folder)
    return dict(hardware(), version=release(), disk_free_gb=round(disk.free/1e9, 1), disk_total_gb=round(disk.total/1e9, 1))
