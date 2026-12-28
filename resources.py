"""What this machine is made of, read from the system itself for the platform strip."""
import platform
import re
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
            memory = None if integrated else round(int(core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE"))/1e9, 1)
            key = (clean(str(core.get_property(device, "FULL_DEVICE_NAME"))), integrated, memory)
            gpus[key] = gpus.get(key, 0)+1
    except (ImportError, RuntimeError, ValueError):
        return [], None
    rows = [dict(name=name, integrated=integrated, memory_gb=memory, count=count)
            for (name, integrated, memory), count in gpus.items()]
    return sorted(rows, key=lambda row: not row["integrated"]), npu


@lru_cache(maxsize=1)
def hardware():
    total = field(read("/proc/meminfo"), "MemTotal").split()
    gpus, npu = accelerators()
    return dict(cpu=clean(field(read("/proc/cpuinfo"), "model name")), **cores(),
                memory_gb=round(int(total[0])*1024/1e9, 1) if total else None, gpus=gpus, npu=npu,
                os=field(read("/etc/os-release"), "PRETTY_NAME", "="), kernel=platform.release())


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
