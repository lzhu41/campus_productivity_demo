"""Physical core selection from Linux scheduling and Intel hybrid PMU data."""
import os
from pathlib import Path

from ingest import InputError


DEVICES = Path("/sys/devices")


def _cpulist(path):
    result = set()
    for part in path.read_text("ascii").strip().split(","):
        first, sep, last = part.partition("-")
        if not first.isdecimal() or (sep and not last.isdecimal()):
            raise ValueError
        lo = int(first)
        hi = int(last) if sep else lo
        if not 0 <= lo <= hi:
            raise ValueError
        result.update(range(lo, hi+1))
    return result


def _pmu(name):
    try:
        return _cpulist(DEVICES / name / "cpus")
    except (OSError, ValueError):
        return set()


def topology():
    try:
        allowed = os.sched_getaffinity(0)
        root = DEVICES / "system" / "cpu"
        if not allowed or not allowed <= _cpulist(root / "online"):
            raise ValueError
        performance, efficient = _pmu("cpu_core"), _pmu("cpu_atom")
        groups = {}
        for cpu in sorted(allowed):
            siblings = _cpulist(root / f"cpu{cpu}" / "topology" / "thread_siblings_list")
            if cpu not in siblings:
                raise ValueError
            group = frozenset(siblings)
            for sibling in siblings:
                if groups.setdefault(sibling, group) != group:
                    raise ValueError
        cores = []
        for group in dict.fromkeys(groups.values()):
            cpus = group & allowed
            kind = "?"
            if cpus <= performance and not group & efficient:
                kind = "P"
            elif cpus <= efficient and not group & performance:
                kind = "E"
            cores.append(dict(kind=kind, cpus=sorted(cpus)))
        return dict(cores=cores, total=len(cores), p=sum(c["kind"] == "P" for c in cores),
                    e=sum(c["kind"] == "E" for c in cores))
    except (AttributeError, OSError, ValueError):
        raise InputError("Cannot verify physical CPU topology") from None


def resolve(settings):
    fields = {"auto": set(), "total": {"total"}, "split": {"p", "e"}}
    mode = settings.get("mode") if isinstance(settings, dict) else None
    if (not isinstance(mode, str) or mode not in fields or set(settings) != fields[mode] | {"mode"}
            or any(type(settings[k]) is not int or settings[k] < 0 for k in fields[mode])):
        raise InputError("Invalid physical core settings")
    info = topology()
    cores = info["cores"]
    if mode == "total":
        if not 1 <= settings["total"] <= info["total"]:
            raise InputError("Invalid physical core count")
        cores = cores[:settings["total"]]
    elif mode == "split":
        if info["p"] + info["e"] != info["total"]:
            raise InputError("P/E core types unavailable")
        p, e = settings["p"], settings["e"]
        if not p + e or p > info["p"] or e > info["e"]:
            raise InputError("Invalid P/E core counts")
        cores = ([c for c in cores if c["kind"] == "P"][:p]
                 + [c for c in cores if c["kind"] == "E"][:e])
    return sorted(cpu for core in cores for cpu in core["cpus"])


def verify(pid, cpus):
    """Require the full mask on the leader; runtime threads may pin within it."""
    expected = set(cpus)
    tasks = Path("/proc") / str(pid) / "task"
    try:
        for _ in range(3):
            tids = set(os.listdir(tasks))
            if str(pid) not in tids:
                return False
            try:
                for tid in tids:
                    actual = os.sched_getaffinity(int(tid))
                    if not actual or not actual <= expected or (int(tid) == pid and actual != expected):
                        return False
            except ProcessLookupError:
                continue  # An HTTP handler can exit mid-scan.
            if tids == set(os.listdir(tasks)):
                return True
    except (AttributeError, OSError, ValueError):
        return False
    return False


def bind_worker(settings):
    cpus = resolve(settings)
    try:
        os.sched_setaffinity(0, cpus)
    except (AttributeError, OSError):
        raise InputError("CPU affinity unavailable") from None
    if not verify(os.getpid(), cpus):
        raise InputError("CPU affinity not verified")
    return cpus
