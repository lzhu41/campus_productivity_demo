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
from ingest import InputError
from catalog import Catalog
from workbench import Workbench, profile


def live_point(point):
    """Convert group averages for the live API only; each core already averages SMT."""
    if point.get("source") != "cpu":
        return point
    result = point.copy()
    for kind in ("P", "E"):
        values = [c["percent"] for c in point["cores"] if c["kind"] == kind]
        total = round(sum(values), 2) if values and None not in values else None
        result[kind] = dict(point[kind], percent=total, capacity=len(values)*100)
    return result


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
        if self.path == "/workbench.js":
            return self.send(200, self.server.javascript, "text/javascript")
        if self.path in ("/report", "/download") and self.server.report:
            try:
                return self.send(200, self.server.report.read_bytes(), "text/html", self.path == "/download")
            except FileNotFoundError:
                return self.send(404)
        if self.path == "/samples" and self.server.samples:
            try:
                with self.server.samples.open("rb") as f:
                    offset = max(0, f.seek(0, 2)-512000)
                    f.seek(offset)
                    if offset:
                        f.readline()
                    now = time.time_ns()//1000000
                    points = [json.loads(line) for line in f if line.endswith(b"\n")]
                return self.send(200, json.dumps({"now": now, "points": [
                    live_point(p) for p in points if now-30000 <= p["ts"] <= now]}).encode())
            except FileNotFoundError:
                return self.send(503)
        self.send(404)

    def respond(self, status, **obj):
        self.send(status, json.dumps(obj).encode())

    def work(self, data):
        srv = self.server
        desk = srv.desk
        if not isinstance(data, dict):
            raise InputError("无效请求 / Invalid request")
        token, session = desk.session(self.headers.get("X-Workspace"), self.path == "/session")
        if self.path in ("/session", "/refresh"):
            if self.path == "/refresh":
                if data or not desk.slot.acquire(blocking=False):
                    raise BlockingIOError
                try:
                    srv.catalog = Catalog(srv.args, srv.config, srv.profile)
                finally:
                    desk.slot.release()
            catalog = srv.catalog
            return self.respond(200, token=token, limit=desk.limit, choices=catalog.remote,
                                options=catalog.options, inventory=catalog.inventory,
                                profile=srv.profile, indexes=session.indexes.copy(),
                                jobs=[dict(id=j.id, kind=j.kind, status=j.status) for j in session.jobs])
        if self.path == "/start":
            route = data.pop("route", None)
            catalog = srv.catalog
            config, metadata = catalog.select(route, data)
            if "wav" in data and srv.mode == "demo":
                raise InputError("演示模式不支持语音 / ASR unavailable")

            async def operation(fn):
                return await office(srv.mode, config, fn)
            job_id = desk.start(session, data, operation, srv.search, route, catalog, metadata)
            return self.respond(202, id=job_id)
        job = next((j for j in session.jobs if j.id == data.get("id")), None)
        if not job:
            return self.respond(404, error="任务不存在 / Job unavailable")
        if self.path == "/stop":
            job.cancel.set()
        export = self.path == "/export"
        if export and job.status == "running":
            raise BlockingIOError
        return self.respond(200, job=job.view(export), indexes=session.indexes.copy())

    def do_POST(self):
        if self.path not in ("/ask", "/session", "/start", "/poll", "/stop", "/refresh", "/export"):
            return self.send(404)
        if self.headers.get_content_type() != "application/json":
            return self.send(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= (7000000 if self.path == "/start" else 2048):
                return self.send(413)
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if self.path != "/ask":
                return self.work(data)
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
            if not self.server.desk.slot.acquire(blocking=False):
                raise BlockingIOError
            try:
                answer = asyncio.run(office(self.server.mode, self.server.config, query))
            finally:
                self.server.desk.slot.release()
        except InputError as exc:
            return self.respond(400, error=str(exc))
        except PermissionError:
            return self.respond(403, error="会话已失效，请刷新 / Refresh session")
        except BlockingIOError:
            return self.respond(409, error="另一任务运行中 / Server busy")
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
    parser.add_argument("--weights", type=Path, help="Verified P1 model root for metadata")
    parser.add_argument("--uhd-port-offset", type=int)
    parser.add_argument("--ir-root", type=Path)
    parser.add_argument("--hf-root", type=Path)
    parser.add_argument("--vl-root", type=Path)
    parser.add_argument("--max-concurrency", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--workspaces", type=Path, default=Path(".local/workspaces"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.mode = args.mode
        server.desk = Workbench(args.workspaces, args.max_concurrency)
        server.report, server.samples = args.report, args.samples
        server.config = {} if args.mode == "demo" else tomllib.loads(args.config.read_text("utf-8-sig"))
        server.javascript = Path("workbench.js").read_bytes()
        server.args = args
        server.profile = profile(args.mode, server.config, args.weights)
        server.catalog = Catalog(args, server.config, server.profile)
        asyncio.run(prepare(server, Path(tmp)))
        server.page = server.page.replace(b"{{report}}", str(bool(args.report)).lower().encode())
        server.page = server.page.replace(b"{{samples}}", str(bool(args.samples)).lower().encode())
        server.serve_forever()
