"""The system load of one finished task: cut from the sampler's file, and kept beside the task record.

The sampler's file holds only about a day, so what a task saw is copied out when it ends.
Every series shares one time grid, so a page can zoom and point at them together.
"""
import json
import os
import re
import tempfile
from pathlib import Path

import metrics_export

PAD_MS = 3000  # a little before and after, to see the machine settle
POINTS = 1500
KEEP = 300
VERSION = 2  # of a kept copy: 2 tells the cards of one model apart
OLD_NOTE = "旧版记录：同型号的多张卡可能合并为一条曲线"


def grid(records, start, end):
    """[(title, unit, {line name: values})] on a shared grid; None where nothing was sampled."""
    step = max(200, (end-start)/POINTS)
    size = int((end-start)/step)+1
    charts = {}

    def add(chart, unit, name, ts, value):
        if isinstance(value, (int, float)) and start <= ts <= end:
            cell = charts.setdefault((chart, unit), {}).setdefault(name, {}).setdefault(int((ts-start)/step), [0, 0])
            cell[0] += value
            cell[1] += 1

    records = list(records)
    # the model of a card only labels it; two of the same are two cards, told apart by their bus
    cards = {r["pci"] for r in records if re.fullmatch(r"GPU\d+", r.get("source", "")) and r.get("pci")
             and not r["pci"].startswith("0000:00:")}
    bus = lambda pci: f" · {pci[5:7]}" if len(cards) > 1 and pci in cards else ""
    for r in records:
        ts, source = r["ts"], r.get("source", "")
        if source == "cpu":
            for kind, title in (("P", "P 核"), ("E", "E 核"), ("LPE", "LPE 核")):
                cores = [c["percent"] for c in r.get("cores", []) if c.get("kind") == kind and c.get("percent") is not None]
                if cores:
                    add(f"CPU {title} 利用率（整机，逐核相加）", "%", title, ts, sum(cores))
            logical = [x for c in r.get("cores", []) for x in c.get("logical", []) if x is not None]
            if logical:
                add("CPU 按服务（按逻辑线程计）", "%", "整机", ts, sum(logical))
            add("内存占用", "GB", "整机已用", ts, r.get("ram_gb"))
            add("内存按服务", "GB", "整机已用", ts, r.get("ram_gb"))
        elif source == "dram":
            add("内存带宽", "GB/s", "读", ts, r.get("read"))
            add("内存带宽", "GB/s", "写", ts, r.get("write"))
        elif re.fullmatch(r"GPU\d+", source):
            integrated = str(r.get("pci", "")).startswith("0000:00:")
            label = "核显" if integrated else f"独显 {r.get('name') or source}".strip()+bus(str(r.get("pci", "")))
            add(f"{label} 利用率", "%", label, ts, r.get("percent"))
            add(f"{label} {'已分配内存（含在系统内存中）' if integrated else '显存'}", "GB", label, ts, r.get("gb"))
        elif source == "npu":
            add("NPU 利用率", "%", "NPU", ts, r.get("percent"))
        elif source == "svc":
            for name, s in r.get("groups", {}).items():
                add("CPU 按服务（按逻辑线程计）", "%", name, ts, s.get("cpu"))
                add("内存按服务", "GB", name, ts, s.get("host_gb"))
                add("显存按服务"+("（各卡合计）" if len(cards) > 1 else ""), "GB", name, ts, s.get("vram_gb"))
                for pci, busy in (s.get("gpu") or {}).items():
                    add(f"{'核显' if pci.startswith('0000:00:') else '独显'}{bus(pci)}利用率按服务", "%", name, ts, busy)
    # the machine first, then who used it: processor, memory, bandwidth, accelerators
    order = ("CPU P", "CPU E", "CPU LPE", "CPU 按", "内存占用", "内存按", "内存带宽", "独显", "显存按", "核显", "NPU")
    rank = lambda item: next((i for i, head in enumerate(order) if item[0][0].startswith(head)), len(order))
    result = []
    for (title, unit), lines in sorted(charts.items(), key=rank):
        out = []
        for name, cells in lines.items():
            values = [round(cells[i][0]/cells[i][1], 2) if i in cells else None for i in range(size)]
            # a service that stayed at nothing for the whole task only clutters the chart
            floor = .5 if unit == "%" else .05
            if "按服务" not in title or name.startswith("整机") or max(v for v in values if v is not None) >= floor:
                out.append(dict(name=name, v=values))
        out.sort(key=lambda line: not line["name"].startswith("整机"))  # the whole machine leads
        if any("按服务" not in title or not line["name"].startswith("整机") for line in out):
            result.append(dict(title=title, unit=unit, lines=out))
    return dict(step=step, size=size, charts=result)


def span(rows):
    """(start, end) of a task's requests from their stage times, or None."""
    times = [(row["ts"][k], row["ts"][k]+row["ms"].get(k, 0)) for row in rows for k in row.get("ts", {})
             if isinstance(row["ts"][k], (int, float))]
    return (min(t[0] for t in times), max(t[1] for t in times)) if times else None


def task_lanes(rows, labels=("total", "ttft")):
    """One lane per request while they are few; many short ones are packed by overlap instead."""
    bars = []
    for n, row in enumerate(rows, 1):
        parts = [[row["ts"][k], row["ts"][k]+row["ms"].get(k, 0), k] for k in row.get("ts", {}) if k not in labels]
        if parts:
            bars.append((n, sorted(parts)))
    if len(bars) <= 12:
        return [dict(name="预热" if rows[n-1].get("warm") else f"请求 {n}", bars=parts) for n, parts in bars]
    lanes = []
    for n, parts in sorted(bars, key=lambda b: b[1][0][0]):
        lane = next((l for l in lanes if l[0] <= parts[0][0]), None)
        if lane is None:
            lanes.append(lane := [0, []])
        lane[0] = max(p[1] for p in parts)
        lane[1].extend(parts)
    return [dict(name=f"在途 {i}", bars=lane[1]) for i, lane in enumerate(lanes, 1)]


def cut(samples, start, end, lanes):
    since, until = start-PAD_MS, end+PAD_MS
    records = [record for _, record in metrics_export.records(samples, since, until)] if samples else []
    return dict(start=since, end=until, task=[start, end], lanes=lanes, **grid(records, since, until))


def of_task(samples, view):
    """The load of a web task from its saved view, or None when it has no stage times."""
    rows = view.get("rows") or []
    window = span(rows)
    return cut(samples, *window, task_lanes(rows)) if window else None


def of_run(samples, record):
    """The load of a library build from its history record."""
    end = record["ts"]
    start = end-record.get("seconds", 0)*1000
    lanes = [dict(name=name, bars=[[start+a, start+b, name] for a, b in pieces])
             for name, pieces in (record.get("timeline") or {}).items()]
    return cut(samples, start, end, lanes or [dict(name="建库", bars=[[start, end, "建库"]])])


def sampled(data):
    """The slots of the grid for which a copy holds any reading."""
    return {i for chart in data["charts"] for line in chart["lines"]
            for i, value in enumerate(line["v"]) if value is not None}


def covers(data, kept):
    return all(data.get(key) == kept.get(key) for key in ("start", "step", "size")) and sampled(kept) <= sampled(data)


def trim(folder, pinned):
    """Drop the oldest copies over KEEP. Another visitor may be doing the same; no failure here
    takes a chart away from the one who asked."""
    ages = []
    for path in folder.glob("*.json"):
        try:
            if path.stem not in pinned:
                ages.append((path.stat().st_mtime, path))
        except OSError:
            pass
    for _, old in sorted(ages)[:-KEEP]:
        try:
            old.unlink(missing_ok=True)
        except OSError:
            pass


def stored(folder, name, make, pinned=()):
    """The kept copy, or one made now if the sampler's file still covers the task. A copy of an
    earlier version is made anew, unless the samples left no longer reach all that it shows."""
    path = Path(folder)/(name+".json")
    kept = None
    try:
        kept = json.loads(path.read_text("utf-8"))
        if kept.get("version") == VERSION:
            return kept
    except (OSError, ValueError):
        pass
    data = make()
    old = kept and dict(kept, note=OLD_NOTE)
    if not data or not data["charts"]:
        return old or data
    if kept and kept.get("charts") and not covers(data, kept):
        return old
    data = dict(data, version=VERSION)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # a file of its own: two visitors may open the same record at once
    handle, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, separators=(",", ":"))
        os.replace(part, path)
    finally:
        Path(part).unlink(missing_ok=True)
    trim(path.parent, pinned)
    return data
