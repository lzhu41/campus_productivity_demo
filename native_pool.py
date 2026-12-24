"""Linux resident IR processes. Public snapshots never include credentials."""
import asyncio
import json
import secrets
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException
from pathlib import Path


@dataclass(frozen=True)
class Client:
    client: object
    url: str
    auth: str = field(repr=False)

    async def infer(self, *args):
        import httpx
        from services import active_stage
        try:
            response = await asyncio.wait_for(self.client.post(
                self.url, headers={"Authorization": self.auth}, json=args,
                timeout=120, follow_redirects=False), 125)
            response.raise_for_status()
            result = response.json()
            ms = float(response.headers["X-Inference-Ms"])
        except (httpx.HTTPError, TimeoutError, KeyError, ValueError, TypeError):
            raise RuntimeError("Native inference failed") from None
        current = active_stage.get()
        if current:
            trace, name = current
            trace.internal[name] = round(trace.internal.get(name, 0) + ms, 3)
        return result


class Child:
    def __init__(self, spec):
        self.spec = spec
        self.instance = secrets.token_hex(16)
        self.auth = "Bearer " + secrets.token_urlsafe(32)
        self.control = self.proc = self.port = None
        self.url = ""
        self.load_ms = self.start_ms = self.error = None
        self.status = "loading"

    def launch(self):
        folder, target, kind = self.spec
        start = time.perf_counter()
        self.control, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with peer:
            self.proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).with_name("ir_worker.py")), str(peer.fileno())],
                pass_fds=(peer.fileno(),), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.control.settimeout(120)
        self.control.sendall(json.dumps([str(folder), target, kind, self.auth, self.instance]).encode())
        self.port, path, self.load_ms = json.loads(self.control.recv(4096))
        self.url = f"http://127.0.0.1:{self.port}{path}"
        if not self.healthy():
            raise RuntimeError
        self.start_ms = round((time.perf_counter()-start)*1000, 3)

    def healthy(self):
        if self.proc.poll() is not None:
            return False
        conn = HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("GET", "/health", headers={"Authorization": self.auth})
            response = conn.getresponse()
            return response.status == 200 and response.read(64) == self.instance.encode()
        except (OSError, HTTPException):
            return False
        finally:
            conn.close()

    def release(self):
        if self.control:
            self.control.close()
        if self.proc:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.port:
            # Allow TIME_WAIT, but never share a port with a live listener.
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", self.port))
                probe.listen()
            self.port = None


class Pool:
    def __init__(self):
        self._children = {}
        self._lock = threading.Lock()
        # Serialize lifecycle changes without blocking snapshots during a cold load.
        self._lifecycle = threading.RLock()
        self._closed = False

    def _online(self, child):
        if not child or child.status != "online":
            return False
        if child.proc.poll() is not None:
            child.status, child.error = "fault", "Native worker exited"
            return False
        return True

    def state(self, id):
        with self._lock:
            child = self._children.get(id)
            online = self._online(child)
            return dict(state=child.status if child else "stopped",
                        url=child.url if online else "",
                        instance=child.instance if online else None,
                        load_ms=child.load_ms if online else None,
                        start_ms=child.start_ms if online else None,
                        error=child.error if child else None)

    def check(self, id):
        with self._lock:
            child = self._children.get(id)
            if not self._online(child):
                return False
        if not child.healthy():
            return False
        with self._lock:
            return self._children.get(id) is child and self._online(child)

    def start(self, id, spec):
        with self._lifecycle:
            if self._closed or sys.platform != "linux":
                raise RuntimeError("Native pool unavailable")
            if spec[2] not in ("embedding", "rerank", "det", "rec"):
                raise ValueError("Unsupported native model")
            if self.check(id):
                if self._children[id].spec != spec:
                    raise ValueError("Native model changed; stop first")
                return
            if id in self._children:
                raise RuntimeError("Existing native instance unhealthy; stop explicitly before starting")
            with self._lock:
                if sum(c.proc is not None and c.proc.poll() is None
                       for c in self._children.values()) >= 4:
                    raise RuntimeError("Native process limit reached")
                child = self._children[id] = Child(spec)
            try:
                child.launch()
            except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError):
                self._release(child)
                with self._lock:
                    child.status, child.error = "fault", "Native model startup failed"
                raise RuntimeError(child.error) from None
            with self._lock:
                child.status = "online"

    def _release(self, child):
        try:
            child.release()
        except (OSError, subprocess.TimeoutExpired):
            with self._lock:
                child.status, child.error = "fault", "Native release not verified"
            raise RuntimeError(child.error) from None

    def stop(self, id):
        with self._lifecycle:
            with self._lock:
                child = self._children.get(id)
                if not child:
                    return
                child.status, child.error = "fault", "Native release pending"
            self._release(child)
            with self._lock:
                del self._children[id]

    def close(self):
        with self._lifecycle:
            self._closed = True
            for id in tuple(self._children):
                try:
                    self.stop(id)
                except RuntimeError:
                    continue
            if self._children:
                raise RuntimeError("Native release not verified")

    def bind(self, api, key, id):
        with self._lock:
            child = self._children.get(id)
            if not self._online(child):
                raise RuntimeError("Native model unavailable")
            kind = child.spec[2]
            if key not in (("doc", "query") if kind == "embedding" else (kind,)):
                raise ValueError("Native role mismatch")
            if kind in ("det", "rec"):
                ocr = dict(api.config["ocr"])
                ocr[key] = child.url
                ocr[key+"_headers"] = {"Authorization": child.auth}
                api.config = dict(api.config, ocr=ocr)
            else:
                api.native[key] = Client(api.client, child.url, child.auth)
