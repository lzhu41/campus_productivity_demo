"""Create a standalone P1 report from synthetic compare.py batches only."""
import argparse
import json
from statistics import mean
from html import escape
from pathlib import Path


STAGES = {"plan": "日期规划", "calendar": "日程", "terms": "检索词", "query_embedding": "向量",
          "recall": "FAISS", "rerank": "精排", "answer": "回答", "ttft": "回答首字", "total": "端到端"}
STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>P1 会议助手 · 实测报告</title>
<style>body{max-width:1180px;margin:3% auto;padding:0 3%;background:#f2f6fa;color:#162e45;font:16px/1.65 system-ui}
section{background:white;border:1px solid #dbe4e9;border-radius:14px;padding:2%;margin:20px 0;overflow:auto}
h1{font-size:clamp(25px,4vw,45px);margin:0}h2{margin:0;color:#006961}strong{color:#006961}
table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;text-align:right;border-bottom:1px solid #dae4ed}th{background:#eaf2f5}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#152e46;color:white;padding:16px}
small{color:#4e6478}summary{cursor:pointer;padding:10px}i{background:#0d8979;height:9px;display:inline-block}
svg{width:100%;min-width:650px}a{color:#075a63}code{overflow-wrap:anywhere}</style>
<main><small>CASE 1　/　P1　·　2026-12-24　·　合成办公问题</small><h1>会议助手：延迟与吞吐</h1>
<p>固定问题：2030-04-08 的项目评审会议几点开始，需要准备什么？使用 11 个合成块、一次只读日程查询、召回 10、重排 3。无用户原文。单位为毫秒、成功请求/秒，P50 / P95 采用最近秩。</p>"""


def pct(a, b):
    return f"{(a/b-1)*100:+.1f}%" if a is not None and b else "N/A"


def pair(stats, stage):
    return " / ".join(str(stats[stage][k]) for k in ("p50", "p95")) if stage in stats else "N/A"


def timeline(batch, points):
    start = batch["start"]
    scale = 900 / (batch["end"]-start)
    out = ['<h3>同机时间轴 · 200 ms 档，单路</h3><p>横轴为整批请求，从左到右。上排为阶段，下排为资源原始点；悬停查看数值。</p>',
           '<svg viewBox="0 0 1050 275">']
    for row in batch["requests"]:
        for i, (k, label) in enumerate(STAGES.items()):
            if k not in row["ts"] or k == "total":
                continue
            x = (row["ts"][k]-start)*scale + 125
            out.append(f'<rect x="{x}" y="8" width="{row["ms"][k]*scale}" height="20" '
                       f'fill="hsl({i*47},55%,38%)"><title>{label} {row["ms"][k]}ms</title></rect>')
    for j, (src, key, label) in enumerate([("cpu", "P", "P 核 %"), ("cpu", "E", "E 核 %"),
                                          ("dram", "read", "内存读 GB/s"), ("GPU0", "percent", "GPU %")]):
        y = 82+j*54
        samples = []
        for point in points:
            if point["source"] != src or not start <= point["ts"] <= batch["end"]:
                continue
            val = point.get(key)
            if isinstance(val, dict):
                val = val["percent"]
            if val is not None:
                samples.append((point["ts"]-start, val))
        peak = max((v for _, v in samples), default=None)
        out.append(f'<text x="0" y="{y-10}" font-size="13">{label}</text>'
                   f'<path d="M125 {y}h900" stroke="#cad6df"/>')
        if peak is None:
            out.append(f'<text x="130" y="{y-8}">N/A</text>')
        for t, v in samples:
            out.append(f'<circle cx="{125+t*scale}" cy="{y-40*v/(100 if key!="read" else peak or 1)}" '
                       f'r="2.1" fill="#096c7c"><title>+{t:.0f}ms · {v}</title></circle>')
    out.append(f'</svg><small>0 至 {batch["end"]-start:.0f} ms · 百分比满量程 100，内存读按当批峰值缩放。</small>')
    out.append('<table><tr><th>资源<th>原始样本数<th>平均实际间隔 ms<th>均值<th>峰值</tr>')
    for source, key, label in [
            ("cpu", "P.percent", "P 核 %"), ("cpu", "E.percent", "E 核 %"),
            ("cpu", "P.mhz", "P 核 MHz"), ("cpu", "E.mhz", "E 核 MHz"),
            ("cpu", "ram_gb", "已用内存 GB"), ("dram", "read", "DRAM 读 GB/s"),
            ("dram", "write", "DRAM 写 GB/s"), ("GPU0", "percent", "B70 %"),
            ("GPU0", "mhz", "B70 MHz"), ("GPU0", "gb", "显存 GB"),
            ("GPU0", "read", "显存读 GB/s"), ("GPU0", "write", "显存写 GB/s"),
            ("GPU0", "rx", "PCIe RX GB/s"), ("GPU0", "tx", "PCIe TX GB/s")]:
        series = [p for p in points if p["source"] == source and start <= p["ts"] <= batch["end"]]
        intervals = [p["interval_ms"] for p in series if p.get("interval_ms")]
        values = []
        for p in series:
            value = p
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is not None:
                values.append(value)
        out.append(f'<tr><td>{label}<td>{len(values)}<td>{round(mean(intervals),2) if intervals else "N/A"}'
                   f'<td>{round(mean(values),4) if values else "N/A"}<td>{max(values,default="N/A")}</tr>')
    return "".join(out) + '</table>'


def section(folder):
    files = list(folder.glob("[0-9]*-*.json"))
    batches = [json.loads(p.read_text("utf-8")) for p in files]
    batches.sort(key=lambda r: (r["interval"], r["concurrency"]))
    first = batches[0]
    full = first["mode"] == "external"
    title = "全链路 · " + escape(first["model"]) if full else "真实检索 · 规则规划与原文摘录（无 LLM）"
    baseline = {b["concurrency"]: b["stats"] for b in batches if b["interval"] == 0}
    one = baseline[1]
    peak = max(b["stats"]["success_per_s"] for b in batches) or 1
    slow = max((k for k in STAGES if k not in ("total", "ttft") and k in one),
               key=lambda k: one[k]["p50"], default=None)
    ok = sum(b["stats"]["success"] for b in batches)
    n = sum(len(b["requests"]) for b in batches)
    out = [f'<section><h2>{title}</h2><p><strong>{ok}/{n} 成功（{ok/n:.1%}）</strong> · '
           f'采集关闭时单路 P50 / P95：{pair(one,"total")} ms。'
           f'单路阶段中位耗时最长的是{STAGES.get(slow,"未知")}（{pair(one,slow)} ms）。</p>',
           '<table><tr><th>监控 ms<th>并发<th>成功/总数<th>端到端 P50 / P95<th>TTFT P50 / P95<th>吞吐<th>吞吐变化<th>P95 变化</tr>']
    details = ['<details><summary>查看各阶段 P50 / P95（ms）</summary><table><tr><th>监控 / 并发</th>',
               ''.join(f'<th>{label}</th>' for label in STAGES.values()) + '</tr>']
    plot = ""
    for batch in batches:
        interval, c, s = batch["interval"], batch["concurrency"], batch["stats"]
        base = baseline[c]
        q = s["success_per_s"]
        out.append(f'<tr><td>{interval or "关"}<td>{c}<td>{s["success"]}/{len(batch["requests"])}'
                   f'<td>{pair(s,"total")}<td>{pair(s,"ttft")}<td><i style="width:{80*q/peak}px"></i> {q}'
                   f'<td>{pct(q,base["success_per_s"])}<td>{pct(s.get("total",{}).get("p95"),base.get("total",{}).get("p95"))}</tr>')
        details.append(f'<tr><td>{interval or "关"} / {c}</td>' + ''.join(
            f'<td>{pair(s,k)}</td>' for k in STAGES) + '</tr>')
        if interval == 200 and c == 1:
            points = [json.loads(line) for line in (folder/"200-1.jsonl").read_text().splitlines()]
            plot = timeline(batch, points)
    return "".join(out) + '</table>' + "".join(details) + '</table></details>' + plot + '</section>'


def publish(folders, output):
    html = STYLE + "".join(section(p) for p in folders)
    html += """<section><h2>方法与边界</h2>
<p>每条链路先预热两次，再按关、200 ms、1 s 顺序，各跑 1、2、4 路。表中变化相对同并发关闭采集。仅一轮、相同问题、可能命中前缀缓存；小样本 P95 接近最大值，不能将干扰或调度波动全部归因于采集。吞吐按批次墙钟计，延迟不含排队与建库。成功表示流程与引用校验通过，不等同于答案正确率。</p>
<p>Core i7-13700，8P+8E。CPU 上运行 OVMS 2026.5.0：BGE-large-zh-v1.5 INT8、BGE reranker-large INT8；FAISS CPU 1.16.1。UHD 770 未枚举。B70 仅供大模型，官方 vLLM XPU v0.35.0，35B-A3B AWQ INT4 g32 是联调配置，不是 27B。全链路含规划、检索词、回答三次调用；TTFT 从最终请求到首个正文增量，包含在回答耗时内。未列出的链路没有计入成绩。</p>
<p>CPU 按 /proc/stat 差分，物理核按 SMT 兄弟平均、每核上限 100%。内存为总量减可用量。IMC 按 perf 实际间隔差分；GPU 按 xpu-smi 独立约 1 秒刷新，PCIe RX/TX N/A（未返回计数器），不以理论带宽替代。时间轴用 P1 本机时间对齐，不跨机相减。</p>
<p>合成语音和图片另行通过 OVMS Whisper large v3 turbo FP16、PP-OCRv5 mobile det + rec 验证，不计入文本批次。另一主机上的私有库仅本地检索，不参与本表，不展示原文或来源。检索批次与全链路分时执行，前者运行时有模型传输流量，不宜直接相减。</p>
<p>运行时：Python 3.12，vLLM 关闭 CUDA Graph（eager），上下文 8192，最多 4 序列，显存系数 0.88。镜像 <code>vllm/vllm-openai-xpu:v0.35.0@sha256:93ce21e9347e3087b2292dda4b3e3a64aa9b40a1d2155f658d7c4263ea376e6f</code>。</p>
<h3>复现</h3><p>按仓库 README 准备服务、配置与虚拟环境，在 P1 项目根目录运行。关闭其他采集器，PERF 指向可读取 IMC 的 perf。</p>
<pre>python compare.py --mode extract --samples 12 --store bench-retrieval --perf "$PERF"
python compare.py --mode external --samples 8 --store bench-full --perf "$PERF"
python report.py bench-retrieval bench-full --output report.html</pre></section></main></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(html, "utf-8")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.folders, args.output)
