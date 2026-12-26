"""Package the last minutes of the sampler's records for download.

The archive holds the records exactly as sampled (raw.jsonl), one spreadsheet-friendly CSV per
source and a short description of the machine.
"""
import csv
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

MAX_MINUTES = 120  # about 80 MB of records; more would strain the page's own process
SLACK_MS = 10_000  # sources are written by separate threads, so lines are only roughly in order
BLOCK = 1 << 20


def backwards(path):
    """Complete lines of a file, newest first."""
    with path.open("rb") as f:
        position, tail = f.seek(0, 2), None
        while position:
            step = min(BLOCK, position)
            position -= step
            f.seek(position)
            parts = f.read(step).split(b"\n")
            if tail is None:
                parts.pop()  # empty, or a line the sampler is still writing
            else:
                parts[-1] += tail
            if not parts:
                continue
            tail = parts.pop(0)
            yield from reversed(parts)
        if tail:
            yield tail


def records(path, since, until):
    """(line, record) pairs inside the window, oldest first; also reads the rotated file."""
    found = []
    for name in (path, path.with_name(path.name+".1")):
        if not name.is_file():
            continue
        for line in backwards(name):
            try:
                record = json.loads(line)
                ts = record["ts"]
            except (ValueError, KeyError, TypeError):
                continue
            if ts < since-SLACK_MS:
                return sorted(found, key=lambda pair: pair[1]["ts"])
            if since <= ts <= until:
                found.append((line, record))
    return sorted(found, key=lambda pair: pair[1]["ts"])


def flatten(value, prefix="", out=None):
    """Nested values become dotted columns; a core is named by its kind and first CPU number."""
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(item, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            label = index
            if isinstance(item, dict) and item.get("ids"):
                label = f"{item.get('kind', '')}{item['ids'][0]}"
                item = {k: v for k, v in item.items() if k not in ("ids", "kind")}
            flatten(item, f"{prefix}.{label}", out)
    else:
        out[prefix] = value
    return out


def table(rows):
    flat, columns = [], {}
    for record in rows:
        row = dict(time=datetime.fromtimestamp(record["ts"]/1000).astimezone().isoformat(timespec="milliseconds"))
        row.update(flatten({k: v for k, v in record.items() if k != "source"}))
        columns.update(dict.fromkeys(row))
        flat.append(row)
    text = io.StringIO()
    writer = csv.DictWriter(text, list(columns))
    writer.writeheader()
    writer.writerows(flat)
    return "\ufeff"+text.getvalue()  # the mark makes Excel read it as UTF-8


def summary(path, since, until, idle_until=None, idle_ms=15_000):
    """Whole-machine load between two times, beside the seconds just before `idle_until`.

    One row per measure with mean and peak, so that two builds can be compared.
    """
    seen, before, labels = {}, {}, {}
    idle_until = since if idle_until is None else idle_until
    for _, record in records(Path(path), idle_until-idle_ms, until):
        if idle_until <= record["ts"] < since:
            continue  # warming up: neither idle nor measured
        source, values = str(record.get("source")), []
        if source == "cpu":
            for kind, name in (("P", "CPU P 核占用 %"), ("E", "CPU E 核占用 %"), ("LPE", "CPU LP-E 核占用 %")):
                values.append((name, (record.get(kind) or {}).get("percent")))
            values.append(("内存已用 GB", record.get("ram_gb")))
        elif source == "dram":
            values += [("DRAM 读 GB/s", record.get("read")), ("DRAM 写 GB/s", record.get("write"))]
        elif source == "npu":
            values.append(("NPU 占用 %", record.get("percent")))
        elif source.startswith("GPU"):
            integrated = str(record.get("pci")).startswith("0000:00:")
            label = labels.setdefault(source, "iGPU" if integrated else f"{record.get('name') or 'dGPU'} #{source[3:]}")
            values += [(f"{label} 占用 %", record.get("percent")), (f"{label} 频率 MHz", record.get("mhz")),
                       (f"{label} {'共享内存' if integrated else '显存'} GB", record.get("gb"))]
        for name, value in values:
            if isinstance(value, (int, float)):
                (before if record["ts"] < idle_until else seen).setdefault(name, []).append(value)
    mean = lambda a: round(sum(a)/len(a), 3) if a else None
    return [dict(name=name, idle=mean(before.get(name)), mean=mean(values), peak=round(max(values), 3))
            for name, values in seen.items()]


def archive(path, minutes, now_ms, machine):
    """Zip bytes for the `minutes` before `now_ms`."""
    since = now_ms-minutes*60_000
    found = records(Path(path), since, now_ms)
    sources = {}
    for _, record in found:
        sources.setdefault(str(record.get("source", "other")), []).append(record)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as zipped:
        stamp = lambda ms: datetime.fromtimestamp(ms/1000).astimezone().isoformat(timespec="seconds")
        zipped.writestr("info.json", json.dumps(dict(
            machine=machine, requested_minutes=minutes, start=stamp(since), end=stamp(now_ms),
            first_sample=stamp(found[0][1]["ts"]) if found else None,
            records={name: len(rows) for name, rows in sources.items()}), ensure_ascii=False, indent=1))
        zipped.writestr("raw.jsonl", b"".join(line+b"\n" for line, _ in found))
        for name, rows in sources.items():
            safe = "".join(c for c in name if c.isalnum() or c in "-_") or "other"
            zipped.writestr(safe+".csv", table(rows))
    return data.getvalue()
