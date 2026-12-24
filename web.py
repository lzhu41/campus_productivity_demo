import argparse
import asyncio
import json
import tempfile
import time
import tomllib
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from campus import Trace, ask, build, load, stage
from services import Demo, External, Extractive


async def office(mode, config, operation):
    if mode == "demo":
        return await operation(Demo())
    import httpx
    cls = Extractive if mode == "extract" else External
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        try:
            return await operation(cls(config, client))
        except httpx.HTTPError as exc:
            raise RuntimeError("模型请求失败") from exc


async def prepare(server, tmp):
    async def index(api):
        await build(Path("samples/office"), tmp, api)
        return load(tmp, api)
    server.search = await office(server.mode, server.config, index)
    page = Path("index.html").read_text("utf-8")
    labels = {"demo": "演示模式", "extract": "OVMS 实测 · 规则摘录"}
    label = labels.get(server.mode)
    if label is None:
        label = "真实推理 · " + server.config["llm"]["model"]
    server.page = page.replace("{{label}}", escape(label)).replace("{{mode}}", server.mode).encode()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def send(self, status, data=b"", mime="application/json", download=False):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="case1-report.html"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, self.server.page, "text/html")
        if self.path in ("/report", "/download") and self.server.report:
            try:
                return self.send(200, self.server.report.read_bytes(), "text/html", self.path == "/download")
            except FileNotFoundError:
                return self.send(404)
        if self.path == "/samples" and self.server.samples:
            try:
                with self.server.samples.open("rb") as f:
                    offset = max(0, f.seek(0, 2)-256000)
                    f.seek(offset)
                    if offset:
                        f.readline()
                    now = time.time_ns()//1000000
                    points = [json.loads(line) for line in f if line.endswith(b"\n")]
                return self.send(200, json.dumps({"now": now, "points": [
                    p for p in points if now-30000 <= p["ts"] <= now]}).encode())
            except FileNotFoundError:
                return self.send(503)
        self.send(404)

    def do_POST(self):
        if self.path != "/ask":
            return self.send(404)
        if self.headers.get_content_type() != "application/json":
            return self.send(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                return self.send(413)
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(data, dict) or set(data) != {"question"}:
                return self.send(400)
            text = data["question"]
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= 200:
                return self.send(400)
            args = argparse.Namespace(text=text.strip(), audio=None, calendar=Path("samples/office.json"))
            ms = Trace()
            async def query(api):
                with stage(ms, "total"):
                    return await ask(args, api, self.server.search, ms)
            answer = asyncio.run(office(self.server.mode, self.server.config, query))
        except (ValueError, RecursionError):
            return self.send(400)
        except (RuntimeError, KeyError, IndexError, OSError, TypeError):
            return self.send(502)
        self.send(200, json.dumps(dict(answer=answer, ms=ms, ts=ms.timestamps, mode=self.server.mode)).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8836)
    parser.add_argument("--mode", choices=["demo", "extract", "external"], default="demo")
    parser.add_argument("--config", type=Path, default=Path("p1.local.toml"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.mode = args.mode
        server.report, server.samples = args.report, args.samples
        server.config = {} if args.mode == "demo" else tomllib.loads(args.config.read_text("utf-8-sig"))
        asyncio.run(prepare(server, Path(tmp)))
        server.page = server.page.replace(b"{{report}}", str(bool(args.report)).lower().encode())
        server.page = server.page.replace(b"{{samples}}", str(bool(args.samples)).lower().encode())
        server.serve_forever()
