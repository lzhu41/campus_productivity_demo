"""One resident IR per Linux process. The main thread loads it; one worker thread runs every inference."""
import json
import os
import secrets
import socket
import sys
import threading
import time
from concurrent.futures import Future
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Full, Queue

import extra_models
import npu


def rank_pairs(rerank, query, texts):
    # This tokenizer IR cannot safely combine multi-document batches.
    scores = [(i, rerank(query, [text])[0][1]) for i, text in enumerate(texts)]
    return sorted(scores, key=lambda item: -item[1])


def load(folder, target, kind):
    if kind in extra_models.KINDS:
        return extra_models.load(folder, target, kind)
    if target == "NPU":
        return npu.load(folder, kind)
    if kind in ("det", "rec"):
        import openvino as ov
        model = ov.Core().compile_model(str(Path(folder) / "model.xml"), target)
        return lambda tensor: model([tensor])[0]
    import openvino_genai as genai
    if kind == "rerank":
        return partial(rank_pairs, genai.TextRerankPipeline(folder, target).rerank)
    return genai.TextEmbeddingPipeline(folder, target).embed_documents


def arguments(kind, body, headers):
    if kind in extra_models.KINDS:
        args = json.loads(body)
        if not extra_models.valid(kind, args):
            raise ValueError
        return args
    if kind in ("embedding", "rerank"):
        args = json.loads(body)
        if (not isinstance(args, list) or len(args) != (2 if kind == "rerank" else 1)
                or (kind == "rerank" and not isinstance(args[0], str))
                or not isinstance(args[-1], list) or not all(isinstance(t, str) for t in args[-1])):
            raise ValueError
        return args

    import numpy as np
    n = int(headers["Inference-Header-Content-Length"])
    if not 0 < n <= 4096:
        raise ValueError
    head = json.loads(body[:n])
    item, = head["inputs"]
    shape = [1, 3, 960, 736] if kind == "det" else [1, 3, 48, 320]
    if (item["name"] != "x" or item["datatype"] != "FP32" or item["shape"] != shape
            or item["parameters"]["binary_data_size"] != len(body)-n
            or head["outputs"][0]["name"] != "fetch_name_0"):
        raise ValueError
    return (np.frombuffer(body, dtype="<f4", offset=n).reshape(shape),)


def encode(kind, result):
    if kind not in ("det", "rec"):
        return json.dumps(result, allow_nan=False).encode(), {}
    import numpy as np
    out = np.ascontiguousarray(result, dtype="<f4")
    head = json.dumps({"outputs": [{
        "name": "fetch_name_0", "shape": out.shape, "datatype": "FP32",
        "parameters": {"binary_data_size": out.nbytes},
    }]}).encode()
    return head + out.tobytes(), {"Inference-Header-Content-Length": str(len(head))}


class Server(ThreadingHTTPServer):
    def __init__(self):
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(("127.0.0.1", 0), Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except (RuntimeError, OSError):
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", **headers):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/octet-stream"
                         if "Inference-Header-Content-Length" in headers else "application/json")
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        token = self.headers.get("Authorization", "")
        return token.isascii() and secrets.compare_digest(token, self.server.auth)

    def do_GET(self):
        if not self.authorized() or self.path != "/health":
            return self.reply(403)
        self.reply(200, self.server.instance.encode())

    def do_POST(self):
        if not self.authorized() or self.path != self.server.path:
            return self.reply(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16 * 1024**2 or "Transfer-Encoding" in self.headers:
                return self.reply(413)
            body = self.rfile.read(size)
            if len(body) != size:
                return self.reply(400)
            args = arguments(self.server.kind, body, self.headers)
        except (ValueError, KeyError, TypeError, IndexError, RecursionError):
            return self.reply(400)
        future = Future()
        try:
            self.server.jobs.put_nowait((args, future))
            data, headers, ms = future.result(timeout=120)
        except (Full, TimeoutError):
            future.cancel()
            return self.reply(503)
        except RuntimeError:
            return self.reply(500)
        headers["X-Inference-Ms"] = str(ms)
        self.reply(200, data, **headers)


def check_mask(cpus):
    if cpus:
        from affinity import verify
        if not verify(os.getpid(), cpus):
            raise RuntimeError("CPU affinity not verified")


def run_jobs(jobs, call, kind, cpus=None):
    while True:
        args, future = jobs.get()
        if not future.set_running_or_notify_cancel():
            continue
        try:
            check_mask(cpus)
            start = time.perf_counter()
            result = call(*args)
            ms = round((time.perf_counter()-start)*1000, 3)
            check_mask(cpus)
            future.set_result((*encode(kind, result), ms))
            del result
        except (RuntimeError, ValueError, TypeError, IndexError, OSError, OverflowError):
            future.set_exception(RuntimeError("Inference failed"))
        finally:
            del args, future


def watch_parent(control):
    # EOF follows process death, not the exit of the web thread that spawned us.
    try:
        control.recv(1)
    finally:
        os._exit(0)


def main():
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    control = socket.socket(fileno=int(sys.argv[1]))
    control.set_inheritable(False)
    folder, target, kind, auth, instance, settings = json.loads(control.recv(65536))
    cpus = None
    if target == "CPU":
        from affinity import bind_worker
        cpus = bind_worker(settings)
    threading.Thread(target=watch_parent, args=(control,), daemon=True).start()
    start = time.perf_counter()
    call = load(folder, target, kind)
    load_ms = round((time.perf_counter()-start)*1000, 3)
    check_mask(cpus)
    with Server() as server:
        server.auth, server.instance, server.kind = auth, instance, kind
        server.path = f"/v2/models/{kind}/infer"
        server.jobs = Queue(maxsize=8)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # a recogniser also reports the address the VL layout process is to call
        upstream = [call.url] if hasattr(call, "url") else []
        control.sendall(json.dumps([server.server_port, server.path, load_ms, *upstream]).encode())
        # Inference runs off the leader: the CPU runtime may pin the thread that calls it to fewer
        # cores while it works, and the leader's mask is what proves the binding.
        worker = threading.Thread(target=run_jobs, args=(server.jobs, call, kind, cpus), daemon=True)
        worker.start()
        worker.join()


if __name__ == "__main__":
    main()
