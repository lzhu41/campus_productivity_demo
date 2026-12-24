import argparse
import asyncio
import json
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from campus import ask, build, load, stage
from services import Demo


class Office(Demo):
    async def answer(self, question, events, evidence, ms):
        schedule = "；".join(f"{e['time']} {e['title']} · {e['room']}" for e in events)
        return f"{schedule or '当天没有会议记录'} [日程]\n{evidence['1']} [1]"


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def send(self, status, data=b"", mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, self.server.page, "text/html")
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
            ms = {}
            with stage(ms, "total"):
                answer = asyncio.run(ask(args, Office(), self.server.search, ms))
        except (ValueError, RecursionError):
            return self.send(400)
        self.send(200, json.dumps(dict(answer=answer, ms=ms, mode="demo")).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8836)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, HTTPServer((args.host, args.port), Handler) as server:
        asyncio.run(build(Path("samples/office"), Path(tmp), Office()))
        server.search = load(Path(tmp), Office())
        server.page = Path("index.html").read_bytes()
        server.serve_forever()
