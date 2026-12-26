"""Render one synthetic CPU/UHD export batch. No model or workspace access."""
import argparse
import json
import math
from datetime import datetime, timezone, timedelta
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEVICES = ("CPU", "UHD770")
LEVELS = (1, 2, 4)
STAGES = dict(plan="日期规划", calendar="日程工具", terms="生成检索词",
              query_embedding="查询向量", recall="FAISS 召回", rerank="重排",
              answer="回答与引用", ttft="↳ 回答首字")


def load_batch(folder):
    jobs = {}
    for device in DEVICES:
        for level in ("build", *LEVELS):
            data = json.loads((folder / f"{device}-{level}.json").read_text("utf-8-sig"))
            job = data.get("job", data)
            opts, route, rows = job["options"], job["route"], job["rows"]
            build = level == "build"
            valid = (job["kind"] == "build" and opts.get("sample") is True) if build else (
                job["kind"] == "bench" and opts["parallel"] == level and opts["warm"] == 1
                and opts["total"] == 8 and opts["index"] == jobs[device, "build"]["created"])
            if not (valid and job["status"] == "done" and len(rows) == (1 if build else 9)
                    and sum(r["warm"] for r in rows) == (0 if build else 1)
                    and all(r["ok"] and r["finished"] for r in rows)
                    and all(route[k] == device for k in ("doc", "query_embedding", "rerank", "asr", "det", "rec"))
                    and all(route[k] == "B70" for k in ("plan", "terms", "answer"))
                    and all(route[k] == "CPU" for k in ("calendar", "index", "recall"))
                    and not any({"ocr", "det", "rec", "asr"} & r["ms"].keys() for r in rows)):
                raise ValueError(f"不完整或不符合预设的批次：{device} {level}")
            for key in ("doc", "query_embedding", "rerank", "plan", "terms", "answer"):
                model = job["profile"][key]
                engine = "OVMS" if key in ("doc", "query_embedding", "rerank") else "vLLM"
                if not model[4].startswith(engine) or (jobs and model[:5] !=
                        jobs["CPU", "build"]["profile"][key][:5]):
                    raise ValueError("模型、精度或引擎不一致")
            jobs[device, level] = job
    return jobs


def quantile(rows, key, p):
    values = sorted(row["ms"][key] for row in rows)
    return values[math.ceil(len(values)*p/100)-1]


def table(head, rows):
    def line(tag, cells):
        return "<tr>" + "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in cells) + "</tr>"
    return ('<div class="scroll"><table><thead>' + line("th", head.split()) + "</thead><tbody>"
            + "".join(line("td", row) for row in rows) + "</tbody></table></div>")


STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1160px;padding:clamp(14px,3vw,38px);
font:16px/1.65 system-ui,sans-serif;color:#162f45;background:#f2f6f8;font-variant-numeric:tabular-nums}
section,header{background:white;padding:clamp(14px,2vw,26px);margin:14px 0;border-radius:14px}
header{background:#103449;color:white}a{color:inherit;float:right}h1,h2,p{margin:6px 0 12px}
h1{font-size:clamp(23px,3vw,34px)}h2{font-size:20px}small{color:#51687a}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:9px;border-bottom:1px solid #dfebef}th{background:#edf4f7}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#edf4f7}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.bar{display:grid;grid-template-columns:7em 1fr 5em;align-items:center;margin:6px 0;font-size:14px}
i{height:13px;background:#007569;border-radius:2px}.gpu i{background:#95540b}
strong{text-align:right}code{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold}
@media(max-width:760px){.pair{grid-template-columns:1fr}a{display:block;float:none}}
@media print{body{background:white}a{display:none}section{break-inside:avoid}}
"""


def render(jobs):
    groups = {(d, n): [r for r in jobs[d, n]["rows"] if not r["warm"]]
              for n in LEVELS for d in DEVICES}
    stamp = min(r["nodes"]["plan"]["ts"] for rows in groups.values() for r in rows)
    date = datetime.fromtimestamp(stamp/1000, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    metrics, stages, builds, rates, tails = [], [], [], {}, {}
    for (d, n), rows in groups.items():
        seconds = jobs[d, n]["summary"]["seconds"]
        rates[d, n] = len(rows)/seconds
        tails[d, n] = quantile(rows, "total", 95)
        lengths = [r["nodes"]["answer"]["usage"]["completion_tokens"] for r in rows]
        metrics.append([f"{n} 路 · {d}", "8/8", f"{seconds:.3f}", f"{rates[d,n]:.3f}",
                        quantile(rows, "total", 50), tails[d, n], quantile(rows, "ttft", 50),
                        quantile(rows, "ttft", 95), f"{min(lengths)}–{max(lengths)}"])
    for key, label in STAGES.items():
        stages.append([label] + [f"{quantile(rows,key,50):.2f} / {quantile(rows,key,95):.2f}"
                                 for rows in groups.values()])
    for d in DEVICES:
        row = jobs[d, "build"]["rows"][0]
        ms, count = row["ms"], row["counts"]["doc"]
        builds.append([d, count, *[ms[k] for k in ("parse", "chunk", "doc", "index", "save", "total")],
                       f"{1000*count/ms['doc']:.1f}"])

    def chart(title, values):
        bars = []
        for (d, n), v in values.items():
            css = "gpu" if d == "UHD770" else "cpu"
            bars.append(f'<div class="bar {css}"><span>{n} 路 · {d}</span>'
                        f'<i style="width:{100*v/max(values.values()):.2f}%"></i>'
                        f'<strong>{v:.3f}</strong></div>')
        return f'<div><h2>{title}</h2>{"".join(bars)}</div>'

    best = max(rates, key=rates.get)
    fastest = min(groups, key=lambda k: quantile(groups[k], "total", 50))
    tail = max(groups["UHD770", 4], key=lambda r: r["ms"]["total"])["ms"]
    profile = jobs["CPU", 1]["profile"]
    models = table("任务 模型 精度 引擎", [[label, profile[k][0], profile[k][1], profile[k][4]]
                    for k, label in [("doc", "文档与查询"), ("rerank", "重排"), ("answer", "三次生成")]])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>P1 · CPU 与 UHD 770 对照</title>
<style>{STYLE}</style><body><header><!--download-->P1　/　{date} UTC+8　/　合成办公文本
<h1>外围模型放在 CPU 还是 UHD 770？</h1>
交互优先选 <b>{fastest[0]} · {fastest[1]} 路</b>，端到端 P50 为 {quantile(groups[fastest],"total",50):.0f} ms。
批处理优先选 <b>{best[0]} · {best[1]} 路</b>，本批最高 {rates[best]:.3f} req/s。主模型始终在 B70。</header>
<section><div class="pair">{chart("吞吐 · req/s ↑", rates)}{chart("端到端 P95 · ms ↓", tails)}</div>
<p>四路下，CPU 相对 UHD 770 的吞吐变化为 {rates['CPU',4]/rates['UHD770',4]-1:+.1%}，
P95 相差 {tails['CPU',4]-tails['UHD770',4]:+.1f} ms。两图均从零起，各自以本图最大值为满幅。</p>
<small>每组 8 个正式样本，最近秩 P95 即最大值。短批次只适合初筛，不代表长期尾延迟或容量上限。</small></section>
<section><h2>01　建库 · 每端一次，无预热</h2>
{table("外围 块数 解析 分块 文本向量 FAISS 保存 总计 编码块/s", builds)}
<small>合成 Markdown → 分块 → 向量 → FAISS 持久化及加载。单位 ms，块/s 仅除以编码时间；不是稳定态或冷启动结论。</small></section>
<section><h2>02　在线问答 · 48/48 成功（100%）</h2>
{table("并发与外围 成功 计时秒 req/s P50 P95 首字P50 首字P95 回答token范围", metrics)}
<p>每组单独预热 1 次并排除，吞吐按成功数除以正式批次墙钟时间。在线复用对应设备建出的索引，不含建库、浏览器和网络往返。首字指最终回答阶段的首字，不是提交至首字。</p>
<small>输出长度来自模型 usage。成功意味着通过工作台引用格式及编号检查；并发导出不含回答正文和引用列表，无法确认逐字、语义或引用来源一致。</small></section>
<section><h2>03　请求内各阶段 · P50 / P95（ms）</h2>
{table("阶段 " + " ".join(f"{n}路·{d}" for d,n in groups), stages)}
<p>四路 UHD 770 最慢的同一请求：查询向量 {tail['query_embedding']} ms，重排 {tail['rerank']} ms，
回答 {tail['answer']} ms。查询与重排取自整链路，不是隔离单模型测试。首字包含在回答内；各阶段分位数不可直接相加。</p>
<p>建议先在图中选「外围模型用 {best[0]}」，保留 B70 负责生成。若 CPU 另有负载，可把后台文本向量计算移到核显作为待测方案；
本批没有混合路由或资源竞争对照，不据此声称能加速。</p></section>
<section><h2>04　复现与边界</h2>{models}
<p>Core i7-13700 / UHD 770，Arc Pro B70 固定。按采集说明：两预设各建一次内置样例库，选择对应索引，
固定提问「2030-04-08 项目评审需要准备什么？」。并发 1、2、4，各预热 1、正式 8。工作台默认 temperature=0、关闭思考，
生成参数和问题未随导出记录。日程查询及 FAISS 在 CPU，召回 10、重排取 3。未走 ASR 或 OCR。</p>
<small>只汇总这 8 份工作台导出，不含历史报告、私有文档或原生 GenAI。
离线复算：<code>python presets.py render EXPORT_DIR presets.html</code></small></section></body></html>"""


def serve(path, host, port):
    content = path.read_bytes()
    page = content.replace(b"<!--download-->", '<a href="/download" download>下载离线 HTML</a>'.encode())

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            if self.path not in ("/", "/report", "/download"):
                return self.send_error(404)
            download = self.path == "/download"
            data = content if download else page
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
            self.send_header("Content-Length", str(len(data)))
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="P1-presets.html"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer((host, port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("render")
    build.add_argument("folder", type=Path)
    build.add_argument("output", type=Path)
    publish = commands.add_parser("serve")
    publish.add_argument("file", type=Path)
    publish.add_argument("--host", default="127.0.0.1")
    publish.add_argument("--port", type=int, default=8839)
    args = parser.parse_args()
    if args.action == "render":
        args.output.write_text(render(load_batch(args.folder)), "utf8")
    else:
        serve(args.file, args.host, args.port)
