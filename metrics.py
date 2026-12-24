import math
from html import escape


def report(records, seconds, path):
    ok = [row for row in records if row["ok"]]
    stats = dict(success=len(ok), failed=len(records)-len(ok),
                 success_per_s=round(len(ok)/seconds, 3))
    for key in sorted({key for row in ok for key in row["ms"]}):
        values = sorted(row["ms"][key] for row in ok if key in row["ms"])
        stats[key] = {f"p{p}": values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)}
    parts = ['<!doctype html><meta charset="utf-8"><title>Case 1</title>',
             '<style>body{font:15px system-ui;margin:3%;color:#193044}div{display:flex;'
             'height:23px;background:#eff4fa}span{overflow:hidden;color:white}</style>',
             f'<h1>Case 1 · {escape(records[0]["mode"])} · ms</h1>',
             f'<p>{len(ok)}/{len(records)} OK · {stats["success_per_s"]} req/s · {seconds*1000:.1f} ms</p>']
    names = sorted({name for r in records for name in r["ms"]} - {"total", "ttft"})
    for row in records:
        parts.append(f'<p>{row["id"][:8]} · {row.get("error", "OK")} · {row["ms"]["total"]} ms</p><div>')
        parts.append(f'<i style="width:{row["start_ms"]/seconds/10}%"></i>')
        for name, ms in row["ms"].items():
            if name in names:
                parts.append(f'<span title="{name}: {ms} ms" style="background:hsl('
                             f'{names.index(name)*47} 55% 35%);width:{ms/seconds/10}%">{name}</span>')
        parts.append('</div><small>' + ' · '.join(f'{k} {v}' for k, v in row["ms"].items()) + '</small>')
    path.write_text("".join(parts), "utf-8")
    return stats
