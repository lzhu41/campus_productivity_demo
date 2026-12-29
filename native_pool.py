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

import affinity
from extra_models import KINDS
from ingest import InputError


@dataclass(frozen=True)
class Client:
    client: object
    url: str
    auth: str = field(repr=False)
    extra: dict = field(default_factory=dict)  # fields added to a pipeline request

    async def infer(self, *args):
        import httpx
        from services import active_stage
        if self.extra:
            args = [dict(args[0], **self.extra)]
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


class Pipeline:
    """A whole-pipeline service for the build, which calls it from its file threads."""

    def __init__(self, client):
        self.url, self.auth, self.extra = client.url, client.auth, client.extra

    def ask(self, request):
        import httpx
        try:
            response = httpx.post(self.url, headers={"Authorization": self.auth}, json=[dict(request, **self.extra)],
                                  timeout=120, trust_env=False)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            raise RuntimeError("OCR 服务调用失败 / OCR service failed") from None


class Child:
    def __init__(self, spec, settings=None):
        self.spec = spec
        self.settings, self.cpus = None, []
        if spec[1] == "CPU":
            if settings is None:
                settings = {"mode": "auto"}
            if not isinstance(settings, dict):
                raise InputError("Invalid CPU settings")
            self.settings = settings.copy()
            self.cpus = affinity.resolve(self.settings)
        elif settings is not None and (not spec[1].startswith("GPU") or not isinstance(settings, dict)
                                       or settings.keys() != {"card"}):
            raise InputError("CPU settings require a CPU service")
        elif settings is not None:  # which B70 card: already resolved into the target of the spec
            self.settings = settings.copy()
        self.instance = secrets.token_hex(16)
        self.auth = "Bearer " + secrets.token_urlsafe(32)
        self.control = self.proc = self.port = None
        self.url = ""
        self.upstream = None  # a recogniser's own address; never part of a snapshot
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
        self.control.settimeout(300)
        self.control.sendall(json.dumps([str(folder), target, kind, self.auth, self.instance,
                                         self.settings]).encode())
        self.port, path, self.load_ms, *upstream = json.loads(self.control.recv(4096))
        self.upstream = upstream[0] if upstream else None
        self.url = f"http://127.0.0.1:{self.port}{path}"
        if not self.healthy() or not self.matches_affinity():
            raise RuntimeError
        self.start_ms = round((time.perf_counter()-start)*1000, 3)

    def matches_affinity(self):
        return not self.cpus or affinity.verify(self.proc.pid, self.cpus)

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
            proc = getattr(child, "proc", None)
            return dict(state=child.status if child else "stopped",
                        pid=proc.pid if proc and proc.poll() is None else None,
                        url=child.url if online else "",
                        instance=child.instance if online else None,
                        load_ms=child.load_ms if online else None,
                        start_ms=child.start_ms if online else None,
                        affinity=child.settings.copy() if child and child.settings else None,
                        cpus=child.cpus.copy() if online else [],
                        verified=bool(online and child.cpus),
                        error=child.error if child else None)

    def upstream(self, id):
        with self._lock:
            child = self._children.get(id)
            return child.upstream if self._online(child) else None

    def check(self, id):
        with self._lock:
            child = self._children.get(id)
            if not self._online(child):
                return False
        healthy = child.healthy()
        matches = child.matches_affinity()
        with self._lock:
            if self._children.get(id) is not child or not self._online(child):
                return False
            if not matches:
                child.status, child.error = "fault", "CPU affinity not verified"
                return False
            return healthy

    def start(self, id, spec, settings=None):
        with self._lifecycle:
            if self._closed or sys.platform != "linux":
                raise RuntimeError("Native pool unavailable")
            if spec[2] not in ("embedding", "rerank", "det", "rec", *KINDS):
                raise ValueError("Unsupported native model")
            candidate = Child(spec, settings)
            if self.check(id):
                current = self._children[id]
                if current.spec != spec or (settings is not None and current.settings != candidate.settings):
                    raise InputError("Native model or settings changed; explicit replacement required")
                return
            if id in self._children:
                raise RuntimeError("Existing native instance unhealthy; stop explicitly before starting")
            with self._lock:
                if sum(c.proc is not None and c.proc.poll() is None
                       for c in self._children.values()) >= 16:
                    raise RuntimeError("Native process limit reached")
                child = self._children[id] = candidate
            try:
                child.launch()
            except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError):
                self._release(child)
                with self._lock:
                    child.status, child.error = "fault", "Native model startup failed"
                raise RuntimeError(child.error) from None
            with self._lock:
                child.status = "online"

    def apply(self, id, spec, settings):
        with self._lifecycle:
            if spec[1] != "CPU" or not isinstance(settings, dict):
                raise InputError("CPU settings required")
            settings = settings.copy()
            affinity.resolve(settings)  # Never tear down a good instance for invalid input.
            previous = self._children.get(id)
            if not previous:
                return self.start(id, spec, settings)
            if previous.spec != spec or not self.check(id):
                raise InputError("Native instance changed or unhealthy; stop first")
            self.stop(id)
            try:
                self.start(id, spec, settings)
            except (RuntimeError, ValueError):
                try:
                    self.stop(id)
                    self.start(id, previous.spec, previous.settings)
                except (RuntimeError, ValueError):
                    raise InputError("CPU replacement and rollback failed") from None
                raise InputError("CPU replacement failed; previous settings restored") from None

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
            # the integrated GPU's VL services also stand in for the multimodal pipeline's two roles
            roles = ("doc", "query") if kind == "embedding" else (kind, "vllm_"+kind) if kind.startswith("vl_") else (kind,)
            if key not in roles:
                raise ValueError("Native role mismatch")
            if kind in ("det", "rec"):
                ocr = dict(api.config["ocr"])
                ocr[key] = child.url
                ocr[key+"_headers"] = {"Authorization": child.auth}
                api.config = dict(api.config, ocr=ocr)
            else:
                api.native[key] = Client(api.client, child.url, child.auth)
