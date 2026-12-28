"""Linux P1 host sampler. Load per model service by name; no prompt or document data."""
import argparse
import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path
from statistics import mean


CPU = Path("/sys/devices/system/cpu")


def cpus(text):
    result = set()
    for item in text.strip().split(","):
        ends = item.split("-")
        result.update(range(int(ends[0]), int(ends[-1])+1))
    return result


def topology():
    types = {}
    for kind, pmu in (("P", "cpu_core"), ("E", "cpu_atom")):
        path = Path("/sys/devices") / pmu / "cpus"
        if path.exists():
            types.update({i: kind for i in cpus(path.read_text())})
    groups = {}
    for n in sorted(cpus((CPU / "online").read_text())):
        base = CPU / f"cpu{n}" / "topology"
        key = tuple((base / item).read_text().strip() for item in ("physical_package_id", "core_id"))
        groups.setdefault(key, []).append(n)
    return low_power([(types.get(ids[0], "?"), ids) for ids in groups.values()])


def low_power(groups, root=None):
    """Core Ultra's low-power island: efficiency cores that have no L3 cache."""
    shared = {ids[0]: ((root or CPU)/f"cpu{ids[0]}/cache/index3").exists() for _, ids in groups}
    if not any(shared.values()):
        return groups
    return [("LPE" if kind == "E" and not shared[ids[0]] else kind, ids) for kind, ids in groups]


def counters():
    rows = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            name, *ticks = line.split()
            values = list(map(int, ticks[:8]))
            rows[int(name[3:])] = (sum(values), sum(values[3:5]))
    return rows


def load_percent(before, after):
    total = after[0] - before[0]
    idle = after[1] - before[1]
    return round(100 * (total-idle)/total, 2) if total > 0 and 0 <= idle <= total else None


def average(values):
    return round(mean(values), 2) if values and None not in values else None


def cpu_sample(groups, old, now):
    cores = []
    for kind, ids in groups:
        usage = [load_percent(old[i], now[i]) if i in old and i in now else None for i in ids]
        freq = []
        for i in ids:
            try:
                freq.append(int((CPU / f"cpu{i}/cpufreq/scaling_cur_freq").read_text()) / 1000)
            except (ValueError, OSError):
                freq.append(None)
        cores.append(dict(kind=kind, ids=ids, logical=usage, percent=average(usage), mhz=average(freq)))
    mem = {k: int(v.split()[0]) for k, v in
           (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
    # Memory sizes are binary (1 GB = 2**30 bytes), as cards and DIMMs are sold: a B70 reads 32 GB.
    row = {"cores": cores, "ram_gb": round((mem["MemTotal"]-mem["MemAvailable"])/2**20, 4),
           "ram_total_gb": round(mem["MemTotal"]/2**20, 2)}
    for kind in ("P", "E", "LPE"):
        row[kind] = {k: average([c[k] for c in cores if c["kind"] == kind])
                     for k in ("percent", "mhz")}
    return row


def usable_perf(wanted, root=Path("/usr/lib")):
    """The perf to run: a kernel upgrade leaves the configured one, or the system wrapper,
    without tools for the running kernel, while the tools of another version still work."""
    found = sorted(root.glob("linux-tools/*/perf"), reverse=True)
    for path in [wanted, *map(str, found)]:
        try:
            if path and subprocess.run([path, "--version"], capture_output=True, timeout=5).returncode == 0:
                return path
        except (OSError, subprocess.SubprocessError):
            continue
    return wanted or "perf"


def dram(out, perf, interval, stop):
    # the bare PMU name covers every controller in perf 6.8 and 7.0; perf 6.8 rejects "_*"
    events = ",".join(f"uncore_imc_free_running/data_{name}/" for name in ("read", "write"))
    cmd = [perf, "stat", "-a", "-x,", "-I", str(interval), "-e", events]
    try:
        with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True, env={**os.environ, "LC_ALL": "C"}) as proc:
            last = 0.
            previous = {}
            measured = False
            try:
                for line in proc.stderr:
                    if stop.is_set():
                        break
                    fields = line.strip().split(",")
                    if len(fields) < 6 or fields[2] != "MiB":
                        continue
                    elapsed = float(fields[0])
                    if elapsed != last:
                        previous = {}
                        delta = elapsed - last
                        last = elapsed
                    if delta <= 0 or float(fields[5]) < 99.9:
                        continue
                    key = "read" if "data_read" in fields[3] else "write"
                    previous[key] = round(float(fields[1])*1048576/1e9/delta, 5)
                    if len(previous) == 2:
                        out.put(dict(source="dram", ts=time.time_ns()//1000000,
                                     interval_ms=round(delta*1000, 3), **previous))
                        measured = True
            finally:
                proc.terminate()
        if not measured and not stop.is_set():  # perf ran and gave nothing: say so in the samples
            out.put(dict(source="dram", error="perf/IMC unavailable", ts=time.time_ns()//1000000))
    except (OSError, ValueError):
        out.put(dict(source="dram", error="perf/IMC unavailable", ts=time.time_ns()//1000000))


def gpu_values(data):
    def value(group, key, scale=1):
        channels = data.get(group, {}).get(key, {})
        if not isinstance(channels, dict) or len(channels) != 1:
            return None
        val = next(iter(channels.values()))
        if isinstance(val, dict):
            val = val.get("current")
        return round(val * scale, 6) if isinstance(val, (int, float)) else None
    return dict(pci=data.get("pci_bdf"), percent=value("utilization", "gpu_percent"), mhz=value("frequency", "gpu_frequency_mhz"),
                gb=value("memory", "used_mib", 1/1024), read=value("memory", "read_kbps", 1e-6),
                write=value("memory", "write_kbps", 1e-6), rx=value("pcie", "rx_kbps", 1e-6),
                tx=value("pcie", "tx_kbps", 1e-6), window_s=data.get("timestamps", {}).get("elapsed_seconds"))


def drm_clients(pci, root=Path("/proc")):
    """The driver's counters of every readable process using one GPU, once per client."""
    clients = {}
    for path in root.glob("[0-9]*/fdinfo/*"):
        try:
            text = path.read_text()
        except OSError:
            continue
        if "drm-pdev" not in text:
            continue
        rows = dict(line.split(":", 1) for line in text.splitlines() if line.startswith("drm-"))
        if rows.get("drm-pdev", "").strip() == pci:
            clients[rows.get("drm-client-id", str(path)).strip()] = rows
    return clients


def shared_gb(pci, root=Path("/proc")):
    """System memory allocated to one integrated GPU (i915: system, xe: gtt).

    xpu-smi reports a host-wide figure for i915 and none for xe. The allocated
    total is used: i915 reports zero resident pages for an idle, loaded model.
    """
    unit = dict(KiB=1024, MiB=1048576, GiB=1073741824)
    clients = drm_clients(pci, root)
    total = 0
    for rows in clients.values():
        for key, value in rows.items():
            if key.startswith(("drm-total-system", "drm-total-gtt", "drm-total-stolen")):
                number, *suffix = value.split()
                total += int(number)*unit.get(suffix[0] if suffix else "", 1)
    return round(total/1e9, 4) if clients else None


def process_memory(pids, group=None, root=Path("/proc")):
    """System and video memory held by these processes in GB; None for what cannot be read.

    `group` is (anonymous, shared, swapped) bytes counted once for the whole group.
    File pages count as far as the processes have them mapped (their proportional share), which
    is where weight files show; other file cache is left out. Swapped pages are reported apart.
    """
    unit = dict(KiB=1024, MiB=1048576, GiB=1073741824)
    size = lambda text: int(text.split()[0])*unit.get((text.split()+[""])[1], 1)
    anon = shared = swapped = mapped = 0
    clients, seen, complete = {}, False, True
    for pid in pids:
        folder = root/str(pid)
        try:
            status = dict(line.split(":", 1) for line in (folder/"status").read_text().splitlines())
            anon += size(status.get("RssAnon", "0 KiB").replace("kB", "KiB"))
            shared += size(status.get("RssShmem", "0 KiB").replace("kB", "KiB"))
            swapped += size(status.get("VmSwap", "0 KiB").replace("kB", "KiB"))
            rollup = dict(line.split(":", 1) for line in (folder/"smaps_rollup").read_text().splitlines()[1:])
            mapped += size(rollup.get("Pss_File", "0 KiB").replace("kB", "KiB"))
            seen = True
            entries = list((folder/"fdinfo").iterdir())
        except (OSError, ValueError):
            complete = False
            continue
        for path in entries:
            try:
                text = path.read_text()
            except OSError:
                continue  # closed since it was listed
            if "drm-pdev" in text:
                rows = dict(line.split(":", 1) for line in text.splitlines() if line.startswith("drm-"))
                clients[rows["drm-pdev"].strip(), rows.get("drm-client-id", str(path)).strip()] = rows
    total = lambda *prefixes: sum(size(value) for rows in clients.values()
                                  for key, value in rows.items() if key.startswith(prefixes))
    if group:
        anon, shared, swapped = group
    elif not seen:
        return dict(host_gb=None, vram_gb=None, swap_gb=None)
    # An integrated GPU's buffers are system memory. i915 charges them to the group's shared
    # pages; xe charges them to no group, so only the driver's own count has them.
    host = anon+mapped+max(shared, total("drm-total-system", "drm-total-gtt", "drm-total-stolen"))
    return dict(host_gb=round(host/2**30, 3), swap_gb=round(swapped/2**30, 3),
                vram_gb=round(total("drm-total-vram")/2**30, 3) if complete else None)


def container_memory(pid, proc=Path("/proc"), sysfs=Path("/sys/fs/cgroup")):
    """The same for a container, found through the cgroup of its first process."""
    try:
        line = next(x for x in (proc/str(int(pid))/"cgroup").read_text().splitlines() if x.startswith("0::"))
        if line == "0::/":
            return None
        group = sysfs/line[4:]
        stat = dict(x.split() for x in (group/"memory.stat").read_text().splitlines())
        swap = group/"memory.swap.current"  # absent where swap accounting is off
        swapped = int(swap.read_text()) if swap.exists() else 0
        return process_memory((group/"cgroup.procs").read_text().split(),
                              (int(stat["anon"]), int(stat["shmem"]), swapped), proc)
    except (OSError, ValueError, KeyError, StopIteration):
        return None


def engine_cycles(pci, root=Path("/proc")):
    """Busy and elapsed counts by (client, engine): xe counts cycles, i915 nanoseconds."""
    result = {}
    now = time.monotonic_ns()
    for client, rows in drm_clients(pci, root).items():
        for key, value in rows.items():
            if key.startswith("drm-engine-") and not key.startswith("drm-engine-capacity-"):
                result[client, key.removeprefix("drm-engine-")] = int(value.split()[0]), now
            elif key.startswith("drm-cycles-"):
                engine = key.removeprefix("drm-cycles-")
                total = rows.get("drm-total-cycles-"+engine)
                if total:
                    result[client, engine] = int(value.split()[0]), int(total.split()[0])
    return result


def busy_percent(before, after):
    """The busiest engine's share of the interval, summed over clients."""
    busy, span = {}, {}
    for key, (cycles, total) in after.items():
        if key in before and total > before[key][1]:
            engine = key[1]
            busy[engine] = busy.get(engine, 0) + max(0, cycles-before[key][0])
            span[engine] = max(span.get(engine, 0), total-before[key][1])
    return round(min(100, max(100*busy[e]/span[e] for e in busy)), 2) if busy else None


def highest(*readings):
    """The highest of the sources that answered, or None."""
    return max((r for r in readings if r is not None), default=None)


def actual_mhz(pci, root=Path("/sys/bus/pci/devices")):
    """The clock the driver reports now: i915 keeps one per card, xe one per GT."""
    found = []
    for pattern in ("drm/card*/gt_act_freq_mhz", "tile*/gt*/freq0/act_freq"):
        for path in (root/pci).glob(pattern):
            try:
                found.append(int(path.read_text()))
            except (OSError, ValueError):
                continue
    return highest(*found)


def vram_total_gb(device):
    try:
        raw = subprocess.check_output(["xpu-smi", "discovery", "-d", str(device), "-j"],
                                      timeout=10, stderr=subprocess.DEVNULL)
        size = int(json.loads(raw).get("memory_physical_size_byte", 0))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError):
        return None
    return round(size/2**30, 2) or None


def card_memory(devices=(0, 1, 2, 3)):
    """(used, total) GB of the discrete GPU, or None when it cannot be read."""
    for device in devices:
        try:
            raw = subprocess.check_output(["xpu-smi", "stats", "-d", str(device), "-j"],
                                          timeout=5, stderr=subprocess.DEVNULL)
            values = gpu_values(json.loads(raw))
        except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
            continue
        if str(values.get("pci")).startswith("0000:00:") or values.get("gb") is None:
            continue
        total = vram_total_gb(device)
        return (values["gb"], total) if total else None
    return None


def gpu_devices():
    """Every GPU xpu-smi knows, as (id, name): one iGPU and up to eight cards."""
    try:
        raw = subprocess.check_output(["xpu-smi", "discovery", "-j"], timeout=20, stderr=subprocess.DEVNULL)
        return discovered(json.loads(raw))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return []


CARD_NAMES = {"0xe223": "Arc Pro B70"}  # what an xpu-smi that does not know the card prints instead


def discovered(data):
    def name(text):
        text = text.replace("Intel(R) ", "").replace("(TM)", "").removesuffix(" Graphics")
        return next((v for k, v in CARD_NAMES.items() if f"[{k}]" in text), text)
    return [(int(item["device_id"]), name(str(item.get("device_name", "")))) for item in data["device_list"]]


def gpu(out, device, stop, name=""):
    last = None
    cycles = {}
    total = vram_total_gb(device)
    while not stop.is_set():
        begin = time.monotonic()
        try:
            raw = subprocess.check_output(["xpu-smi", "stats", "-d", str(device), "-j"],
                                          timeout=5, stderr=subprocess.DEVNULL)
            values = gpu_values(json.loads(raw))
            # Bus 00 holds the integrated GPU, which shares system memory.
            integrated = str(values.get("pci")).startswith("0000:00:")
            if integrated:
                values.update(gb=shared_gb(values["pci"]), total_gb=None)
            else:
                values.update(total_gb=total, name=name)
            # Some drivers and xpu-smi versions report no utilization, and for an iGPU on i915 xpu-smi
            # reports zero while it is fully busy: there the clients' own counters are read as well.
            if values.get("pci") and (integrated or values.get("percent") is None):
                previous, cycles = cycles, engine_cycles(values["pci"])
                values["percent"] = highest(values.get("percent"), busy_percent(previous, cycles))
            if integrated:
                values["mhz"] = highest(values.get("mhz"), actual_mhz(values["pci"]))
        except (OSError, subprocess.SubprocessError, ValueError):
            values = dict(error="xpu-smi unavailable")
        now = time.monotonic()
        out.put(dict(source=f"GPU{device}", ts=time.time_ns()//1000000,
                     interval_ms=round((now-last)*1000, 3) if last else None, **values))
        last = now
        stop.wait(max(0, 1-(now-begin)))


def npu_devices(root=Path("/sys/class/accel")):
    """NPUs whose driver (intel_vpu) exposes a busy-time counter."""
    return sorted(path.parent for path in root.glob("accel*/device/npu_busy_time_us"))


def npu_values(device, before, now):
    """One NPU sample and the (time, busy microseconds) pair the next one subtracts from."""
    def read(name):
        try:
            return int((device/name).read_text())
        except (OSError, ValueError):
            return None
    busy, mhz, used = (read(name) for name in
                       ("npu_busy_time_us", "npu_current_frequency_mhz", "npu_memory_utilization"))
    percent = None
    if before and busy is not None and before[1] is not None and now > before[0]:
        percent = round(min(100, max(0, busy-before[1])/(now-before[0])/1e4), 2)
    values = dict(percent=percent, mhz=mhz, mb=None if used is None else round(used/1e6, 1))
    return values, (now, busy)


def npu(out, device, stop):
    before = None
    while not stop.is_set():
        begin = time.monotonic()
        previous = before
        values, before = npu_values(device, previous, begin)
        out.put(dict(source="npu", ts=time.time_ns()//1000000,
                     interval_ms=round((begin-previous[0])*1000, 3) if previous else None, **values))
        stop.wait(max(0, 1-(time.monotonic()-begin)))


CGROUPS = Path("/sys/fs/cgroup")


def container_names():
    try:
        out = subprocess.check_output(["docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}"],
                                      timeout=5, stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split(None, 1) for line in out.splitlines() if " " in line)


def process_label(pid, main, proc=Path("/proc")):
    """What a process of the page's own service is: the page itself, or the model it serves."""
    if pid == main:
        return "页面服务"
    words = (proc/pid/"cmdline").read_bytes().decode("utf-8", "replace").split("\0")
    program = Path(words[0]).name if words and words[0] else "?"
    if "--model_name" in words[:-1]:
        return words[words.index("--model_name")+1]
    script = next((Path(w).name for w in words[1:] if w.endswith(".py")), "")
    return script or program


def service_groups(names, root=CGROUPS):
    """{name: (cgroup folder or None, process ids)}: one group per model container or local service."""
    groups = {}
    for folder in root.glob("system.slice/docker-*.scope"):
        ident = folder.name[len("docker-"):-len(".scope")]
        try:
            groups[names.get(ident, ident[:12])] = folder, (folder/"cgroup.procs").read_text().split()
        except OSError:
            continue
    for folder in root.glob("user.slice/user-*.slice/user@*.service/app.slice/campus-unified*.service"):
        try:
            pids = (folder/"cgroup.procs").read_text().split()
        except OSError:
            continue
        if folder.stem == "campus-unified" and pids:
            main = min(pids, key=int)
            for pid in pids:
                try:
                    label = process_label(pid, main)
                except OSError:
                    continue
                groups.setdefault(label, (None, []))[1].append(pid)
        else:
            groups[{"campus-unified-monitor": "采样器", "campus-unified-broker": "启停代理"}.get(folder.stem, folder.stem)] = folder, pids
    return groups


def cpu_seconds(folder, pids, proc=Path("/proc")):
    """Processor time used so far, by thread: from the cgroup, or summed over the processes."""
    try:
        if folder is not None:
            return int(dict(x.split() for x in (folder/"cpu.stat").read_text().splitlines())["usage_usec"])/1e6
        ticks = 0
        for pid in pids:
            fields = (proc/pid/"stat").read_text().rpartition(")")[2].split()
            ticks += int(fields[11])+int(fields[12])
        return ticks/os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, KeyError, IndexError):
        return None


def gpu_cycles(pids, root=Path("/proc")):
    """{pci: counters as engine_cycles gives them} for these processes only."""
    cards, now = {}, time.monotonic_ns()
    for pid in pids:
        try:
            entries = list((root/pid/"fdinfo").iterdir())
        except OSError:
            continue
        for path in entries:
            try:
                text = path.read_text()
            except OSError:
                continue
            if "drm-pdev" not in text:
                continue
            rows = dict(line.split(":", 1) for line in text.splitlines() if line.startswith("drm-"))
            pci, client = rows["drm-pdev"].strip(), rows.get("drm-client-id", str(path)).strip()
            found = cards.setdefault(pci, {})
            for key, value in rows.items():
                if key.startswith("drm-engine-") and not key.startswith("drm-engine-capacity-"):
                    found[client, key.removeprefix("drm-engine-")] = int(value.split()[0]), now
                elif key.startswith("drm-cycles-") and rows.get("drm-total-cycles-"+key[11:]):
                    found[client, key[11:]] = int(value.split()[0]), int(rows["drm-total-cycles-"+key[11:]].split()[0])
    return cards


def busy_flag(samples):
    """The web service keeps touching this file while it runs a task."""
    return Path(samples).with_suffix(".busy")


def service_period(flag, now):
    """Seconds between service samples: a task is followed closely, an idle machine cheaply."""
    try:
        return .5 if flag and now - flag.stat().st_mtime < 10 else 1
    except OSError:
        return 1


def services(out, stop, flag=None):
    """Processor and GPU time of each model service every second, or every half while a task runs;
    memory every fifth sample, being dearer."""
    names, groups, memory, before, count = {}, {}, {}, {}, 0
    while not stop.is_set():
        begin = time.monotonic()
        if count % 10 == 0:
            names = container_names()
        groups = service_groups(names)
        found, now = {}, {}
        for name, (folder, pids) in groups.items():
            seconds, cards = cpu_seconds(folder, pids), gpu_cycles(pids)
            now[name] = begin, seconds, cards
            entry = {}
            if name in before:
                at, earlier, old = before[name]
                if seconds is not None and earlier is not None and begin > at:
                    entry["cpu"] = round(max(0, seconds-earlier)/(begin-at)*100, 1)
                gpu_busy = {pci: busy_percent(old[pci], c) for pci, c in cards.items() if pci in old}
                if gpu_busy:
                    entry["gpu"] = gpu_busy
            if count % 5 == 0 or name not in memory:
                # a container's own counter also holds memory its processes share
                memory[name] = (container_memory(pids[0]) if folder is not None and pids and "docker-" in folder.name
                                else process_memory(pids))
            entry.update({k: v for k, v in (memory[name] or {}).items() if k in ("host_gb", "vram_gb") and v is not None})
            found[name] = entry
        before, count = now, count+1
        out.put(dict(source="svc", ts=time.time_ns()//1000000, groups=found))
        # waits in short steps, so that a task starting is noticed at once
        while not stop.is_set() and time.monotonic()-begin < service_period(flag, time.time()):
            stop.wait(.1)


def rotate(log, path, limit):
    """Long-running samplers must not fill the disk: keep the current and one older file."""
    if log.tell() <= limit:
        return log
    log.close()
    path.replace(path.with_name(path.name+".1"))
    return path.open("a", encoding="utf-8")


def pause_flag(samples):
    """While this file exists, next to the sample file, nothing is collected."""
    return Path(samples).with_suffix(".paused")


def supervise(flag, stop, collect):
    """Run `collect` whenever sampling is not paused; idle costs one file check a second."""
    while not stop.is_set():
        if flag.exists():
            stop.wait(1)
        else:
            collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--perf", default="perf")
    parser.add_argument("--gpu", type=int, action="append")
    parser.add_argument("--output", type=Path, default=Path(".local/host.jsonl"))
    parser.add_argument("--max-mb", type=int, default=256, help="keep one older file beyond this size")
    args = parser.parse_args()
    if args.interval < 100:
        parser.error("interval must be at least 100 ms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    args.perf = usable_perf(args.perf)
    names = dict(gpu_devices())
    flag = pause_flag(args.output)
    supervise(flag, stop, lambda: collect(args, names, flag, stop))


def collect(args, names, flag, stop):
    """Sample until the process is asked to stop or sampling is paused."""
    done = threading.Event()  # ends this session's threads, and with them perf and xpu-smi
    rows = queue.SimpleQueue()
    jobs = [threading.Thread(target=dram, args=(rows, args.perf, args.interval, done))]
    jobs.extend(threading.Thread(target=gpu, args=(rows, n, done, names.get(n, "")))
                for n in (args.gpu or sorted(names) or [0]))
    jobs.extend(threading.Thread(target=npu, args=(rows, device, done)) for device in npu_devices()[:1])
    jobs.append(threading.Thread(target=services, args=(rows, done, busy_flag(args.output))))
    groups = topology()
    before = counters()
    prev = time.monotonic()
    target = prev
    log = args.output.open("a", encoding="utf-8")
    try:
        for job in jobs:
            job.start()
        try:
            while not stop.is_set() and not flag.exists():
                target += args.interval / 1000
                if stop.wait(max(0, target-time.monotonic())):
                    break
                current = counters()
                now = time.monotonic()
                rows.put(dict(source="cpu", ts=time.time_ns()//1000000,
                              interval_ms=round((now-prev)*1000, 3), **cpu_sample(groups, before, current)))
                prev, before = now, current
                if now-target >= args.interval/1000:
                    target = now
                while not rows.empty():
                    print(json.dumps(rows.get(), separators=(",", ":")), file=log)
                log.flush()
                log = rotate(log, args.output, args.max_mb * 1024**2)
        finally:
            done.set()
            for job in jobs:
                job.join(timeout=6)
    finally:
        log.close()


if __name__ == "__main__":
    main()
