import argparse
import functools
import asyncio
import base64
import gzip
import hashlib
import json
import logging
import re
import secrets
import signal
import sys
import threading
import time
import tomllib
from copy import deepcopy
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from services import Demo, External, Extractive
from ingest import InputError
import library
import sysload
import native_pool
import boards
import std_ocr
import metrics_export
import resources
import site_info
import bline
import testdata
import vllm_pooling
import tts
import vram
from catalog import Catalog
from extra_models import KINDS
from campus import reason
from chain import exercise
from deployment_config import defaults, plan, validate_settings
from monitor import card_memory, pause_flag
from operator_access import allowed, local_request, operator_socket
from readiness import ROUTE_KEYS, TTL, Services, modality
from workbench import Workbench, profile, validate, load_results, results_csv, next_thread


MAINTENANCE_LIMIT = 900  # seconds: longer than any switch and its rollback


def live_point(point):
    """Convert group averages for the live API only; each core already averages SMT."""
    if point.get("source") != "cpu":
        return point
    result = point.copy()
    for kind in ("P", "E", "LPE"):
        values = [c["percent"] for c in point["cores"] if c["kind"] == kind]
        total = round(sum(values), 2) if values and None not in values else None
        result[kind] = dict(point.get(kind, {}), percent=total, capacity=len(values)*100)
    return result


async def office(mode, config, operation, timeout=30):
    if mode == "demo":
        return await operation(Demo())
    import httpx
    cls = Extractive if mode == "extract" else External
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        try:
            return await operation(cls(deepcopy(config), client))
        except httpx.HTTPError as exc:
            raise RuntimeError("模型请求失败") from exc


def page_bytes(server):
    page = Path("index.html").read_text("utf-8")
    labels = {"demo": "演示模式", "extract": "OVMS 实测 · 规则摘录"}
    label = labels.get(server.mode)
    if label is None:
        label = "Major Model · " + server.config["llm"]["model"]
    site = json.dumps(site_info.SITE).replace("<", "\\u003c")
    return (page.replace("{{label}}", escape(label)).replace("{{mode}}", server.mode)
            .replace("{{site}}", site).replace("{{chart}}", chart_version(server.chart)).encode())


def chart_version(chart):
    """Names the built diagram files being served, so a browser can keep them until they change."""
    return hashlib.sha256(chart["/chart.js"]+chart["/chart.css"]).hexdigest()[:12]


def check_index(session, kind, index, metadata):
    if kind == "build" and index is not None:
        raise InputError("离线建库不使用已有索引 / Offline build does not take an index")
    if kind != "build" and (not isinstance(index, str) or
                            session.index_specs.get(index) != tuple(metadata["query_embedding"][:2])):
        raise InputError("请选择和当前文本向量一致的资料库 / Select a matching library")


def takes_pictures(catalog, key, ident):
    """Whether ident is a service of the multimodal role key that reads pictures as well as words."""
    extra = catalog.extra.get(ident) if isinstance(ident, str) else None
    return bool(extra) and (extra["key"] == key or extra["key"] == key.removeprefix("vllm_") and extra.get("pictures"))


def multimodal_idents(catalog, chosen, needed=vllm_pooling.VL):
    """{role: service} of the multimodal models in needed: both to search a library or ask about it,
    only the embedder to build one. chosen is what 02 picked; no default stands in for it."""
    if (not isinstance(chosen, dict) or not set(needed) <= set(chosen) <= set(vllm_pooling.VL)
            or not all(takes_pictures(catalog, key, ident) for key, ident in chosen.items())):
        raise InputError("请在 02 选择能处理图片的多模态模型（01 需先部署）/ Pick the multimodal models in 02")
    return dict(chosen)


def follow_library(catalog, session, kind, index, metadata, chosen=None):
    """A question against a multimodal library is embedded and reranked by the multimodal
    models, whatever the route says. Returns {key: service} of those; metadata follows."""
    if kind == "build" or not isinstance(index, str) or session.index_pipelines.get(index) != "multimodal":
        return {}
    fixed = multimodal_idents(catalog, chosen)
    metadata["query_embedding"] = catalog.extra[fixed[vllm_pooling.VL_EMBED]]["profile"]
    metadata["rerank"] = catalog.extra[fixed[vllm_pooling.VL_RERANK]]["profile"]
    return fixed


def session_view(desk, session):
    with desk.lock:
        return dict(indexes=session.indexes.copy(), index_models=session.index_specs.copy(),
                    index_pipelines=session.index_pipelines.copy(),
                    jobs=[dict(id=j.id, kind=j.kind, status=j.status) for j in session.jobs
                          if j.status == "running"]+desk.remembered() if desk.history else
                    [dict(id=j.id, kind=j.kind, status=j.status) for j in session.jobs])


def same_instances(observations, frozen):
    return all(state == "online" and inode and frozen.get(id) == inode
               for id, (state, inode) in observations.items()) and observations.keys() == frozen.keys()


def mark_busy(server, stopping):
    """Tell the sampler when a task runs, by keeping a file beside its samples fresh."""
    flag, touched = Path(server.samples).with_suffix(".busy"), 0
    while not stopping.wait(.2):
        try:
            if not server.desk.slot.locked():
                if touched:
                    flag.unlink(missing_ok=True)
                    touched = 0
            elif time.monotonic()-touched > 2:
                flag.touch()
                touched = time.monotonic()
        except OSError:
            touched = 0


def cleanup_idle(server, stopping):
    while not stopping.wait(30):
        if not server.desk.slot.acquire(blocking=False):
            continue
        try:
            services = server.services
            for ident, last in tuple(services.last_use.items()):
                if time.monotonic()-last < 1800:
                    continue
                try:
                    server.pool.stop(ident)
                except (RuntimeError, OSError, ValueError) as exc:
                    logging.warning("Idle release failed: %s (%s)", ident, type(exc).__name__)
                    continue
                services.last_use.pop(ident)
                services.warms.pop(ident, None)
                with server.health_lock:
                    server.health = None
        finally:
            server.desk.slot.release()


class Handler(BaseHTTPRequestHandler):
    timeout = 5
    operator = False

    def log_message(self, *args):
        pass

    def send(self, status, data=b"", mime="application/json", download=False, cache="no-store"):
        self.send_response(status)
        # the page is several hundred KB of text and polls JSON; a slow link needs it small
        text = mime.startswith("text/") or mime == "application/json"
        if text:
            self.send_header("Vary", "Accept-Encoding")
        if text and len(data) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "").lower():
            data = gzip.compress(data, 5)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        if download:
            name = download if isinstance(download, str) else "case1-report.html"
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(data)

    def permitted(self):
        """With <root>/private/access-token present, every TCP request needs it; read each time."""
        access = getattr(self.server, "access", None)
        if self.operator or not access or allowed(access, self.headers):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="campus", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        if not self.permitted():
            return
        if self.operator and not local_request(self.headers, False):
            return self.send(403)
        if self.path == "/":
            return self.send(200, self.server.page, "text/html")
        name, _, version = self.path.partition("?v=")
        if name in ("/chart.js", "/chart.css"):
            # 300 KB that a slow link should fetch once: the page asks under a new name when they change
            mime = "text/javascript" if name.endswith(".js") else "text/css"
            # another version's name, from a page of before or after a release, must not keep these files
            if version and version != chart_version(self.server.chart):
                return self.send(404)
            return self.send(200, self.server.chart[name], mime,
                             cache="private, max-age=31536000, immutable" if version else "no-cache")
        if self.path == "/workbench.js":
            return self.send(200, self.server.javascript, "text/javascript")
        if self.path == "/deployment.js":
            return self.send(200, self.server.deployment_js, "text/javascript")
        if self.path == "/load.js":
            return self.send(200, self.server.load_js, "text/javascript")
        if self.path.split("?")[0] == "/load":
            return self.load_view()
        if self.path == "/library.js":
            return self.send(200, self.server.library_js, "text/javascript")
        if self.path == "/topology":
            from affinity import topology
            try:
                return self.respond(200, **topology())
            except (OSError, ValueError, AttributeError):
                return self.respond(503, error="无法确认可用物理核 / Topology unavailable")
        if self.path == "/platform":
            host, port = self.server.server_address[:2]
            return self.respond(200, **resources.detect(), direct=resources.direct(host, port))
        if self.path == "/testdata":
            return self.respond(200, roles=testdata.listing())
        if self.path.startswith("/testdata/"):
            # only a file that a folder lists, so no path can climb out of testdata/
            role, _, name = self.path.removeprefix("/testdata/").partition("/")
            name = unquote(name)
            if role in testdata.ROLES and testdata.path(role, name):
                folder = testdata.ROLES[role][0]
                mime = {".wav": "audio/wav", ".png": "image/png"}.get(testdata.SUFFIX[folder], "text/plain")
                return self.send(200, testdata.path(role, name).read_bytes(), mime)
            return self.send(404)
        if self.path == "/library":
            srv = self.server
            # the job first: the lists are then never older than what it says has ended
            return self.respond(200, **srv.builder.lists(lambda: dict(
                job=srv.builder.view(), folders=library.folders(srv.datasets), datasets=str(srv.datasets),
                libraries=library.libraries(srv.libraries),
                runs=library.runs(srv.libraries.parent/"library-runs.jsonl"),
                presets=library.presets(srv.libraries.parent/"library-presets.json"))))
        if self.path == "/library/job":
            return self.respond(200, job=self.server.builder.view())
        if self.path.startswith("/library/thumb?"):
            asked = {key: values[0] for key, values in parse_qs(urlsplit(self.path).query).items()}
            try:
                data = library.thumbnail(self.server.libraries, asked.get("name"), asked.get("id", ""),
                                         asked.get("gen"))
            except library.Gone as exc:
                return self.respond(410, error=str(exc))
            except InputError:
                data = None
            return self.send(200, data, "image/jpeg") if data else self.send(404)
        if self.path == "/board":
            return self.respond(200, **boards.read(self.server.boards))
        if self.path == "/results":
            return self.respond(200, now=int(time.time()*1000), rows=load_results(self.server.desk.results, 200, self.server.desk.marks()))
        if self.path == "/results.csv":
            name = time.strftime(f"campus-results-%Y%m%d-%H%M%S.csv")
            return self.send(200, results_csv(load_results(self.server.desk.results, marks=self.server.desk.marks())), "text/csv", name)
        if self.path == "/services":
            srv = self.server
            with srv.health_lock:
                if time.monotonic()-srv.health_time >= 5 or srv.health is None:
                    services = srv.services
                    srv.health = asyncio.run(services.observe(tuple(services.items)))
                    srv.health_services = services
                    srv.health_time = time.monotonic()
                    srv.health_timestamp = int(time.time()*1000)
                items = srv.health_services.rows(srv.health)
            return self.respond(200, services=items, observed_at=srv.health_timestamp, operator=self.operator)
        if self.path in ("/report", "/download") and self.server.report:
            try:
                return self.send(200, self.server.report.read_bytes(), "text/html", self.path == "/download")
            except FileNotFoundError:
                return self.send(404)
        if self.path.split("?")[0] == "/metrics.zip" and self.server.samples:
            return self.export_metrics()
        if urlsplit(self.path).path == "/samples" and self.server.samples:
            now = time.time_ns()//1000000
            since = parse_qs(urlsplit(self.path).query).get("since", [""])[0]
            # outside the window (too old, or ahead of a clock that stepped back): everything again
            since = int(since) if since.isdecimal() and now-30000 <= int(since) <= now else None
            if pause_flag(self.server.samples).exists():
                return self.respond(200, now=now, points=[], paused=True)
            try:
                with self.server.samples.open("rb") as f:
                    offset = max(0, f.seek(0, 2)-4_000_000)  # 30 s with 8 cards
                    f.seek(offset)
                    if offset:
                        f.readline()
                    points = [json.loads(line) for line in f if line.endswith(b"\n")]
                return self.send(200, json.dumps({"now": now, "paused": False, "since": since, "points": [
                    live_point(p) for p in points
                    if now-30000 <= p["ts"] <= now and (since is None or p["ts"] > since)
                    and p.get("source") != "svc"]}).encode())
            except FileNotFoundError:
                return self.send(503)
        self.send(404)

    def load_view(self):
        """GET /load?task=<id> or ?run=<time>: the curves and timeline of one record."""
        srv = self.server
        query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
        data = deployment = probe = None
        if re.fullmatch(r"[0-9a-f]{20}", query.get("task", "")):
            view = srv.desk.recall(query["task"])
            data, deployment = srv.desk.load_of(query["task"], view), (view or {}).get("deployment")
            if data:
                # made anew from the record: copies kept earlier packed many requests under one stage
                data = dict(data, lanes=sysload.task_lanes(view.get("rows") or []))
                if view.get("kind") == "probe":
                    probe = next((f"{s['model']} · {s['device']}" for s in (deployment or {}).values()
                                  if s.get("model") and s.get("device")), None)
        elif query.get("run", "").isdigit() and getattr(srv, "libraries", None) and srv.desk.history:
            runs = library.runs(srv.libraries.parent/"library-runs.jsonl", 100000)
            record = next((r for r in runs if r.get("ts") == int(query["run"])), None)
            if record:
                data = sysload.stored(srv.desk.history.parent/"task-load", "run-"+query["run"],
                                      lambda: sysload.of_run(srv.samples, record),
                                   {"run-%s" % r.get("ts") for r in runs if r.get("pinned")})
        if not data:
            return self.respond(404, error="没有这条记录的时间信息 / No timing for this record")
        return self.respond(200, load=data, deployment=deployment, probe=probe)

    def export_metrics(self):
        """The last N minutes of samples as a zip; one at a time, since it reads a lot."""
        query = parse_qs(urlsplit(self.path).query)
        try:
            minutes = int(query.get("minutes", ["5"])[0])
        except ValueError:
            minutes = 0
        if not 1 <= minutes <= metrics_export.MAX_MINUTES:
            return self.respond(400, error=f"时长须为 1–{metrics_export.MAX_MINUTES} 分钟 / Invalid minutes")
        if not self.server.export_lock.acquire(blocking=False):
            return self.respond(429, error="正在生成另一份数据，请稍后 / Busy")
        try:
            now = time.time_ns()//1000000
            data = metrics_export.archive(self.server.samples, minutes, now, dict(site_info.SITE, **resources.detect()))
        except FileNotFoundError:
            return self.send(503)
        finally:
            self.server.export_lock.release()
        name = time.strftime(f"campus-metrics-%Y%m%d-%H%M%S-{minutes}min.zip")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(data)

    def respond(self, status, **obj):
        self.send(status, json.dumps(obj).encode())

    def maintenance(self, data):
        """Hold the task slot while a release is switched in, so no task starts and is then cut off."""
        srv = self.server
        desk = srv.desk
        if self.headers.get("X-Campus-UI") != "1" or data.get("action") not in ("begin", "end"):
            return self.respond(403, error="仅用于版本更新 / Release updates only")

        def end():
            with desk.lock:
                timer, srv.maintenance = getattr(srv, "maintenance", None), None
            if timer:
                timer.cancel()
                desk.slot.release()

        if data["action"] == "end":
            end()
        else:
            if not desk.slot.acquire(blocking=False):
                raise BlockingIOError
            srv.maintenance = threading.Timer(MAINTENANCE_LIMIT, end)  # an update that died lets go
            srv.maintenance.daemon = True
            srv.maintenance.start()
        return self.respond(200, held=data["action"] == "begin")

    def work(self, data):
        srv = self.server
        desk = srv.desk
        if not isinstance(data, dict):
            raise InputError("无效请求 / Invalid request")
        if self.path == "/maintenance":  # apply.py, which has no workspace of its own
            return self.maintenance(data)
        incoming = self.headers.get("X-Workspace")
        token, session = desk.session(incoming, self.path == "/session")
        if self.path in ("/session", "/refresh", "/preview", "/trial", "/prepare", "/start") \
                and getattr(srv, "libraries", None):
            with desk.lock:
                library.publish(srv.libraries, session)
        if self.path in ("/session", "/refresh"):
            if self.path == "/refresh":
                if data or not desk.slot.acquire(blocking=False):
                    raise BlockingIOError
                try:
                    catalog = Catalog(srv.args, srv.config, srv.profile)
                    if any(srv.pool.state(id)["state"] != "stopped"
                           for id in srv.catalog.native if catalog.native.get(id) != srv.catalog.native[id]):
                        raise InputError("先停止受影响的托管实例 / Stop the affected managed service first")
                    with srv.health_lock:
                        if (catalog.native != srv.catalog.native
                                or catalog.options != srv.catalog.options or catalog.inventory != srv.catalog.inventory):
                            refreshed = Services(catalog, srv.pool)
                            refreshed.last_use = srv.services.last_use
                            refreshed.warms = srv.services.warms
                            srv.catalog, srv.services = catalog, refreshed
                        srv.health = None
                finally:
                    desk.slot.release()
            catalog = srv.catalog
            return self.respond(200, token=token, limit=desk.limit, choices=catalog.remote,
                                prepared=[p["token"] for p in session.prepared.copy().values()
                                          if p["services"] is srv.services and p["until"] > time.monotonic()],
                                options=catalog.options, inventory=catalog.inventory,
                                profile=srv.profile, **session_view(desk, session))
        if self.path == "/upload":
            # add or remove a test input; the same page-only rule as the monitoring switch
            if self.headers.get("X-Campus-UI") != "1" or set(data) not in ({"role", "name", "data"}, {"role", "name"}):
                return self.respond(403, error="仅允许工作台页面 / Workbench page only")
            if not all(isinstance(value, str) for value in data.values()):
                raise InputError("无效上传 / Invalid upload")
            if "data" not in data:
                testdata.remove(data["role"], data["name"])
                return self.respond(200, removed=data["name"])
            try:
                content = base64.b64decode(data["data"], validate=True)
            except ValueError:
                raise InputError("无效上传 / Invalid upload") from None
            return self.respond(200, name=testdata.upload(data["role"], data["name"], content))
        if self.path == "/tts":
            # typed text as a clip for the speech input of 04; not while something is measured
            if self.headers.get("X-Campus-UI") != "1" or set(data) != {"text"}:
                return self.respond(403, error="仅允许工作台页面 / Workbench page only")
            if desk.slot.locked():
                raise BlockingIOError
            clip, seconds = tts.speak(srv.libraries.parent/"tts", data["text"])
            return self.respond(200, wav=base64.b64encode(clip).decode(), seconds=round(seconds, 2))
        if self.path == "/sampling":
            # For the whole machine: a measurement wants no collector running, whoever is watching.
            if self.headers.get("X-Campus-UI") != "1" or set(data) != {"paused"} or type(data["paused"]) is not bool:
                return self.respond(403, error="仅允许工作台页面 / Workbench page only")
            if srv.samples:
                flag = pause_flag(srv.samples)
                flag.touch() if data["paused"] else flag.unlink(missing_ok=True)
            return self.respond(200, paused=data["paused"])
        if self.path == "/board":
            # the listed models and saved combinations; nothing here starts or stops a service
            if self.headers.get("X-Campus-UI") != "1":
                return self.respond(403, error="仅允许工作台页面 / Workbench page only")
            return self.respond(200, **boards.change(srv.boards, data))
        if self.path == "/library":
            return self.library_action(data)
        if self.path == "/record":
            # name, pin or delete one kept task or test result
            if self.headers.get("X-Campus-UI") != "1":
                return self.respond(403, error="仅允许工作台页面 / Workbench page only")
            desk.change_record(data)
            return self.respond(200, jobs=session_view(desk, session)["jobs"])
        if self.path == "/service":
            return self.service_action(session, data)
        if self.path == "/deployment":
            if (set(data) != {"id", "settings"} or not isinstance(data["id"], str)
                    or data["id"] not in srv.services.items):
                raise InputError("无效部署请求 / Invalid deployment")
            return self.respond(200, **plan(srv.services.items[data["id"]], data["settings"],
                                            srv.services.device(data["id"])))
        if self.path in ("/preview", "/prepare", "/trial"):
            return self.prepare_task(session, data)
        if self.path == "/start":
            route = data.pop("route", None)
            if not desk.slot.acquire(blocking=False):
                raise BlockingIOError
            transferred = False
            try:
                catalog = srv.catalog
                services = srv.services
                kind = data.get("kind")
                alone = {}
                if kind == "probe":
                    validate(data, session.indexes, desk.limit)
                    key = data["role"]
                    if key in KINDS:
                        # A stand-alone model is not part of the chain route.
                        ident = route.pop(key, None) if isinstance(route, dict) else None
                        extra = catalog.extra.get(ident) if isinstance(ident, str) else None
                        if not extra or extra["key"] != key:
                            raise InputError("非模型服务 / Not a model endpoint")
                        config, metadata = catalog.select(route, data)
                        metadata[key], valid = extra["profile"], True
                        alone = {key: ident}
                    else:
                        config, metadata = catalog.select(route, data)
                        ident = services.resolve(key, route[key])
                        valid = catalog.options[key][route[key]]["model"]
                    if ident not in services.items or not valid:
                        raise InputError("非模型服务 / Not a model endpoint")
                    instances = self.instances(services, (ident,))
                else:
                    prep_id = data.pop("prepared", None)
                    follow, thread = data.pop("follow", None), None
                    if follow is not None:
                        earlier = next((j for j in session.jobs if j.id == follow and j.status != "running"), None)
                        earlier = earlier.view(export=True) if earlier else desk.recall(follow)
                        if kind != "ask" or not earlier:
                            raise InputError("上一轮对话不存在，请点“新对话” / Start a new chat")
                        thread = next_thread(earlier)
                    validate(data, session.indexes, desk.limit)
                    saved = session.prepared.get(kind)
                    if (not saved or prep_id != saved["token"] or route != saved["route"]
                            or data.get("index") != saved["index"] or modality(kind, data) != saved["modality"]
                            or saved["until"] <= time.monotonic() or saved["services"] is not srv.services):
                        raise InputError("准备已失效，请重新预览和预热 / Prepare again")
                    config, metadata = saved["config"], saved["metadata"]
                    alone = saved["fixed"]
                    check_index(session, kind, data.get("index"), metadata)
                    instances = saved["instances"]
                    if not same_instances(asyncio.run(services.observe(tuple(instances))), instances):
                        session.prepared.pop(kind, None)
                        raise InputError("服务已更换或退出 / Prepare again")

                services.lease(tuple(instances))

                async def guard():
                    observed = await services.observe(tuple(instances))
                    if not same_instances(observed, instances):
                        if kind != "probe":
                            session.prepared.pop(kind, None)
                        raise InputError("服务退出、更换或未就绪 / Service changed or unavailable")

                async def operation(fn):
                    async def bound(api):
                        services.bind(api, dict(route, **alone), instances)
                        return await fn(api)
                    # queued requests of a concurrent bench wait for the model server before their first byte
                    return await office(srv.mode, config, bound, 600 if kind == "bench" else 30)

                deployment = {}
                for ident, instance in instances.items():
                    record = services.public(ident, ("online", instance))
                    deployment[ident] = {k: record[k] for k in (
                        "url", "roles", "choice", "device", "framework", "precision",
                        "model", "settings", "cpus", "verified",
                        "start_ms", "load_ms") if k in record}
                job_id = desk.start(session, data, operation, route, metadata, locked=True,
                                    guard=guard, release=services.release, deployment=deployment,
                                    thread=thread if kind == "ask" else None)
                transferred = True
            finally:
                if not transferred:
                    srv.services.release()
                    desk.slot.release()
            return self.respond(202, id=job_id)
        job = next((j for j in session.jobs if j.id == data.get("id")), None)
        if not job:
            saved = desk.recall(data.get("id")) if self.path in ("/poll", "/export") else None
            if saved:
                return self.respond(200, job=saved, indexes=session.indexes.copy())
            return self.respond(404, error="任务不存在 / Job unavailable")
        if self.path == "/stop":
            job.cancel.set()
        export = self.path == "/export"
        if export and job.status == "running":
            raise BlockingIOError
        return self.respond(200, job=job.view(export), indexes=session.indexes.copy())

    def instances(self, services, ids):
        observed = asyncio.run(services.observe(ids))
        instances = {id: value[1] for id, value in observed.items()}
        if not same_instances(observed, instances):
            raise InputError("服务未就绪或实例不可辨识 / Unavailable or unverified service")
        return instances

    def quota(self, session):
        now = time.monotonic()
        desk = self.server.desk
        for history, limit in ((desk.warm_times, 20), (session.warm_times, 10)):
            while history and now-history[0] >= 60:
                history.popleft()
            if len(history) >= limit:
                wait = int(60-(now-history[0]))+1
                raise InputError(f"预热与试跑达到限额 / Retry in {wait} s")
        desk.warm_times.append(now)
        session.warm_times.append(now)

    def fits(self, services, ident, settings):
        """Keep the large models and the small models within the B70's memory."""
        item = services.items[ident]
        # a local large model sits on the iGPU under the B70 name
        if item.device != "B70" or ident == "B70/vLLM" and site_info.SITE["llm_local"]:
            return
        running = asyncio.run(services.observe(tuple(services.items)))
        if running[ident][0] in ("online", "loading"):
            return
        if ident == bline.IDENT:  # it takes one or two cards and sizes itself to what is free
            cap = settings["vram_cap_gib"]
            for card in range(2):
                memory = card_memory((card,))
                if card and memory is None:
                    break
                vram.bline(min(bline.NEED_GIB, cap or bline.NEED_GIB), memory)
            return
        if item.key == "answer":
            cards = settings["tensor_parallel_size"]*settings["data_parallel_size"]
            for card in range(cards):  # xpu-smi numbers the cards from 0, ahead of the integrated GPU.
                vram.large(settings["gpu_memory_utilization"], card_memory((card,) if cards > 1 else (0, 1, 2, 3)))
            return
        if "loading" in (running.get("B70/vLLM", ("",))[0], running.get(bline.IDENT, ("",))[0]):
            raise InputError("大模型正在加载，完成后再启动小模型 / Wait for the large model")
        card = settings.get("card", 0)
        vram.small(item.key, card_memory((card,)) if len(self.server.catalog.cards) > 1 else card_memory())

    def service_action(self, session, data):
        srv = self.server
        if not isinstance(data.get("id"), str) or not isinstance(data.get("action"), str):
            raise InputError("服务参数无效 / Invalid service fields")
        ident, action = data["id"], data["action"]
        if action not in ("start", "stop", "warm", "apply"):
            raise InputError("无效操作 / Invalid action")
        # Anyone on the page may start or stop. The custom header keeps other sites from doing it.
        if action != "warm" and self.headers.get("X-Campus-UI") != "1":
            return self.respond(403, error="仅允许工作台页面 / Workbench page only")
        fields = {"id", "action"} if action == "warm" else {"id", "action", "confirm"}
        if action == "apply" or action == "start" and "settings" in data:
            fields.add("settings")
        if set(data) != fields or (action != "warm" and data["confirm"] is not True):
            raise InputError("请明确确认受管实例变更 / Confirmation required")
        if not srv.desk.slot.acquire(blocking=False):
            raise BlockingIOError
        session.busy = True
        services = srv.services
        try:
            if ident not in services.items:
                raise InputError("未知服务 / Unknown service")
            if action != "warm" and ident not in srv.catalog.native and ident not in services.managed:
                return self.respond(403, error="非本工作台管理的服务 / Unmanaged service")
            item = services.items[ident]
            services.lease((ident,))
            if action in ("start", "stop", "apply"):
                try:
                    device = services.device(ident)
                    settings = validate_settings(device, data.get("settings", defaults(device)))
                    if device == "CARD" and settings["card"] >= max(1, len(srv.catalog.cards)):
                        raise InputError("没有这张 B70 卡 / No such card")
                    if action == "apply" and device == "CARD":
                        raise InputError("换卡请先停止再启动 / Stop, then start on the other card")
                    if action != "stop":
                        self.fits(services, ident, settings)
                    if ident in services.managed:
                        if action == "start":
                            if asyncio.run(services.observe((ident,)))[ident][0] == "online":
                                return self.respond(200, message="已在运行 / Already running", reused=True)
                        message = services.broker.request(action, id=services.managed[ident],
                                                          settings=settings, confirm=True)["message"]
                        if action == "stop" and asyncio.run(services.observe((ident,)))[ident][0] != "stopped":
                            raise InputError("未确认释放 / Release not verified")
                    elif action == "apply":
                        if item.device != "CPU":
                            raise InputError("此服务没有可调整的 CPU 配置 / CPU service required")
                        srv.pool.apply(ident, srv.catalog.native[ident], settings)
                        self.instances(services, (ident,))
                        message = "已应用，重新预热后执行 / Applied; warm again"
                    elif action == "start":
                        spec = srv.catalog.native[ident]
                        if device == "CARD" and srv.catalog.cards:
                            spec = (spec[0], srv.catalog.cards[settings["card"]], spec[2])
                        srv.pool.start(ident, spec, settings if device == "CARD" else None)
                        self.instances(services, (ident,))
                        message = "服务已就绪 / Ready"
                    else:
                        srv.pool.stop(ident)
                        if srv.pool.state(ident)["state"] != "stopped":
                            raise InputError("未确认释放 / Exit not verified")
                        services.last_use.pop(ident, None)
                        message = "进程已退出 · 监听已释放 / Process and listener released"
                    if action != "start":
                        services.warms.pop(ident, None)
                        for workspace in srv.desk.sessions.copy().values():
                            for kind, prepared in workspace.prepared.copy().items():
                                if ident in prepared["instances"]:
                                    workspace.prepared.pop(kind, None)
                except InputError:
                    raise
                except (RuntimeError, OSError, ValueError) as exc:
                    raise InputError("托管操作失败 / Managed operation failed: "+type(exc).__name__) from exc
            else:
                instance = self.instances(services, (ident,))[ident]
                self.quota(session)
                choice = services.public(ident, ("online", instance))["choice"]
                if item.key in KINDS:
                    route, config = {item.key: choice}, srv.catalog.config
                else:
                    route = dict(srv.catalog.baseline, **{item.key: choice})
                    if item.key == "answer":
                        route.update(plan=choice, terms=choice)
                    config, _ = srv.catalog.select(route, {})

                async def run(api):
                    services.bind(api, route, (ident,))
                    return await services.warm(api, ident, instance)
                ms = asyncio.run(office(srv.mode, config, run))
                message = f"预热完成 / Warmed · {vram.num(ms)} ms"
            return self.respond(200, message=message)
        finally:
            services.release()
            session.busy = False
            with srv.health_lock:
                srv.health = None
            srv.desk.slot.release()

    def library_services(self, data, keys, swap=None):
        """Route, metadata and observed services for a library call; image names the picture model."""
        srv = self.server
        catalog, services = srv.catalog, srv.services
        if srv.mode == "demo":
            raise InputError("演示模式没有资料库 / Not available in demo mode")
        route, image = data.get("route"), data.get("image")
        extra = None
        if "image" in keys:
            extra = catalog.extra.get(image) if isinstance(image, str) else None
            if not extra or extra["key"] not in library.IMAGE_KINDS:
                raise InputError("请选择图像向量模型 / Select an image model")
        config, metadata = catalog.select(route, {})
        if extra:
            metadata["image"] = extra["profile"]
        # the multimodal models are fixed services of the card, not a choice of the route
        fixed = tuple(key for key in keys if key in vllm_pooling.VL)
        ids = {key: image if key == "image" else services.resolve(key, route[key])
               for key in keys if key not in fixed}
        chosen = multimodal_idents(catalog, data.get("vl"), fixed) if fixed else {}
        for key in fixed:
            ids[key] = chosen[key]
            metadata[key] = catalog.extra[ids[key]]["profile"]
        if swap:  # {role: service} taking the place of det and rec
            ids = {key: ident for key, ident in ids.items() if key not in ("det", "rec")}
            for name, ident in swap.items():
                if ident not in catalog.extra:
                    raise InputError("这台机器没有这个 OCR 服务 / OCR service not prepared")
                ids[name], metadata[name] = ident, catalog.extra[ident]["profile"]
        if any(ident not in services.items for ident in ids.values()):
            raise InputError("非模型服务 / Not a model endpoint")
        observed = asyncio.run(services.observe(tuple(ids.values())))
        online = {ident: inode for ident, (state, inode) in observed.items() if state == "online" and inode}
        kind = extra["key"] if extra else None
        bound = dict(route, **{kind: image}) if extra else dict(route)
        bound.update({name: ids[name] for name in (*(swap or ()), *fixed)})
        placed = []
        for ident in sorted(set(ids.values())):
            row = services.public(ident, observed[ident])
            placed.append([ident, row["device"], row.get("card")])
        return services, config, metadata, ids, online, bound, kind, placed

    def library_action(self, data):
        srv = self.server
        desk = srv.desk
        if self.headers.get("X-Campus-UI") != "1":
            return self.respond(403, error="仅允许工作台页面 / Workbench page only")
        action = data.get("action")
        if action == "cancel":
            srv.builder.cancel(data.get("job_id"))
            return self.respond(200, job=srv.builder.view())
        if action == "clear":
            if not desk.slot.acquire(blocking=False):
                raise BlockingIOError
            try:
                removed = library.clear(srv.libraries)
            finally:
                desk.slot.release()
            return self.respond(200, removed=removed)
        if action == "delete":
            if not desk.slot.acquire(blocking=False):
                raise BlockingIOError
            try:
                library.delete(srv.libraries, data.get("name"))
            finally:
                desk.slot.release()
            return self.respond(200, removed=data["name"])
        if action in ("rename_run", "pin_run", "delete_run"):
            runs = srv.libraries.parent/"library-runs.jsonl"
            if action == "rename_run":
                library.rename_run(runs, data.get("ts"), data.get("name"))
            elif action == "pin_run":
                library.pin_run(runs, data.get("ts"), data.get("pinned"))
            else:
                library.delete_run(runs, data.get("ts"))
            return self.respond(200, runs=library.runs(runs))
        if action == "preset":
            # no config removes the named one
            with desk.lock:
                rows = library.save_preset(srv.libraries.parent/"library-presets.json",
                                           data.get("name"), data.get("config"), data.get("rename"))
            return self.respond(200, presets=rows)
        if action == "build":
            return self.library_build(data)
        if action == "search":
            return self.library_search(data)
        raise InputError("无效操作 / Invalid action")

    def library_build(self, data):
        srv = self.server
        desk = srv.desk
        if not desk.slot.acquire(blocking=False):
            raise BlockingIOError
        transferred = False
        try:
            target = library.Library(srv.libraries, data.get("name"))
            if library.status(target.root)[0] == "broken":
                raise InputError("资料库损坏，请删除后重建 / Library broken, delete it first")
            pipeline = data.get("pipeline", "textpdf")
            if pipeline not in library.PIPELINES:
                raise InputError("无效流水线 / Unknown pipeline")
            setup = library.ocr_setup(data)
            impl, deploy = setup["impl"], setup["deploy"]
            library.check_ocr(pipeline, impl)
            ocr = impl != "none"
            official = impl == "official"
            whole = library.WHOLE[impl] if deploy == "whole" else None
            # the service that is called with a whole picture, if the pipeline is not run here
            service_role = whole or ("ocr_vl" if impl == "vl" else None)
            steps = library.ocr_services(setup)
            swap = dict(steps.values())
            home = srv.catalog.args.weights and srv.catalog.args.weights.resolve().parent/"official"
            files, skipped = library.scan(srv.datasets, data.get("dirs"))
            if official and not whole and not (home and std_ocr.Pool.python(home).is_file()):
                raise InputError("这台机器没有安装官方流水线 / Official pipeline not installed")
            # a plain build reads no PDF; otherwise only this project's OCR can also read the text layer
            pdf = data.get("pdf", "ocr") if ocr else "text"
            chunking = data.get("chunking", library.CHUNK_MODE)
            if chunking not in library.CHUNK_MODES:
                raise InputError("无效分块方式 / Unknown chunking")
            size, overlap = data.get("size", library.CHUNK_SIZE), data.get("overlap", library.CHUNK_OVERLAP)
            if not library.valid_cut(size, overlap):
                raise InputError("每块 100–500 字，重叠 0 到每块的一半 / Invalid chunk size")
            if pdf not in library.PDF_MODES:
                raise InputError("无效 PDF 处理方式 / Unknown PDF mode")
            if ocr and impl != "own" and pdf != "ocr":
                raise InputError("只有本项目 PP-OCR 能读 PDF 文字层 / This OCR cannot read the PDF text layer")
            keys = library.PIPELINES[pipeline]["build"]
            services, config, metadata, ids, instances, bound, kind, placed = self.library_services(data, keys, swap)
            if impl == "own" and deploy == "split":
                steps = {role: (role, ids[role]) for role in ("det", "rec") if role in ids}
            missing = [library.STEP_NAMES[step] for step, (_, ident) in steps.items() if ident not in instances]
            if missing:
                raise InputError(f"OCR 未启动：{'、'.join(missing)} / OCR service not running")
            offline = sorted({ident for ident in ids.values() if ident not in instances})
            if offline:
                raise InputError("请先启动服务 / Start first: "+", ".join(offline))
            workers = data.get("workers")
            if workers is not None and not library.valid_workers(workers):
                raise InputError("并发须为 1、2 或 4 / Invalid concurrency")
            signature = {key: " · ".join(metadata[key][:2]) for key in ids}
            dirs, reuse = data["dirs"], data.get("reuse") is True
            # what a saved configuration holds, so the page can match it to measured times
            used = dict(route=data["route"], image=data["image"] if kind else "", workers=workers,
                        pipeline=pipeline, pdf=pdf, chunking=chunking, size=size, overlap=overlap,
                        impl=impl, deploy=deploy, ocr=setup, services=placed)
            models = {key: " · ".join([*metadata[key][:2], metadata[key][-1]]) for key in ids}
            # only a library whose text vectors the online chain can search is offered to it
            # the model whose vectors the text index holds; the online chain searches with it
            models["doc_model"] = metadata["doc" if "doc" in ids else library.VL_EMBED][:2]
            runs = srv.libraries.parent/"library-runs.jsonl"
            samples, measure = getattr(srv, "samples", None), None
            if samples:
                measure = functools.partial(metrics_export.summary, samples)
            srv.libraries.mkdir(parents=True, exist_ok=True)
            services.lease(tuple(instances))
            pool = std_ocr.Pool(home, (workers or {}).get("ocr", 1)) if official and not service_role else None

            def work(progress, cancel):
                if pool:
                    pool.cancel = cancel  # a request that does not return is given up with the build

                async def operation(api):
                    services.bind(api, bound, instances)
                    if pool:
                        urls = {name: services.items[ids[name]].url for name in std_ocr.MODELS}
                        api.config = dict(api.config, ocr=dict(api.config.get("ocr", {}), std=dict(pool=pool, urls=urls)))
                    if service_role:  # the build calls it from its file threads, so without the event loop
                        service = dict(pool=native_pool.Pipeline(api.native[service_role]), urls={})
                        api.config = dict(api.config, ocr=dict(api.config.get("ocr", {}),
                                                               **{"std" if official else "service": service}))

                    async def healthy():
                        if not same_instances(await services.observe(tuple(instances)), instances):
                            raise InputError("服务退出或更换，建库中止 / A service changed")

                    return await target.build(files, skipped, dirs, signature, api, kind,
                                              progress, cancel, healthy, reuse, models, runs,
                                              workers, used, pipeline, measure, pdf, chunking,
                                              size, overlap, impl, deploy)
                return asyncio.run(office(srv.mode, config, operation))

            def finish():
                try:
                    if pool:
                        pool.close()
                finally:  # the task slot is freed whatever closing did
                    services.release()
                    with srv.health_lock:
                        srv.health = None
                    desk.slot.release()

            srv.builder.start(target.name, work, finish, pipeline=pipeline,
                              mode="parallel" if workers else "serial", workers=workers, pdf=pdf, chunking=chunking,
                              size=size, overlap=overlap, impl=impl, deploy=deploy, ocr=setup, dirs=dirs)
            transferred = True
        finally:
            if not transferred:
                desk.slot.release()
        return self.respond(202, job=srv.builder.view())

    def library_search(self, data):
        """Words or a picture, searched the way the library's pipeline says."""
        target = library.Library(self.server.libraries, data.get("name"))
        with library.STORE.read(target.root) as gen:  # one generation from recall to the last picture
            return self.search_generation(library.Library(self.server.libraries, target.name, gen), data)

    def search_generation(self, target, data):
        srv = self.server
        query, picture = data.get("query"), data.get("picture")
        if picture is None:
            if not isinstance(query, str) or not 0 < len(query.strip()) <= 200:
                raise InputError("请输入 1–200 字 / Enter a query")
            query = query.strip()
        chunks, text_matrix, pictures, image_matrix = target.load()
        manifest = target.manifest()
        spec, built = library.ALL_PIPELINES[manifest.get("pipeline", "light")], manifest["signature"]
        if picture is not None:
            if not spec["picture"]:
                raise InputError("该资料库没有图像索引，不支持以图搜图 / No picture index")
            try:
                picture = library.query_picture(base64.b64decode(picture, validate=True))
            except (ValueError, TypeError):
                raise InputError("图像无法解码 / Unreadable image") from None
        keys = spec["words"] if picture is None else spec["picture"]
        # no default stands in for a multimodal model the request does not name
        if manifest.get("pipeline") == "multimodal":
            chosen = data.get("vl")
            if not isinstance(chosen, dict) or not all(chosen.get(k) for k in keys if k in vllm_pooling.VL):
                raise InputError("请在 02 选择多模态向量和重排模型 / Pick the multimodal models in 02")
        services, config, metadata, ids, instances, bound, kind, _ = self.library_services(data, keys)
        notes, usable = [], {}
        for key, ident in ids.items():
            role = "doc" if key == "query_embedding" else key
            label = dict(doc="文本检索", image="图像检索", rerank="重排",
                         vllm_vl_embedding="多模态检索", vllm_vl_rerank="多模态重排")[role]
            if ident not in instances:
                notes.append(f"{label}未执行，服务未启动 / Service offline: {ident}")
            elif role in built and " · ".join(metadata[key][:2]) != built[role]:
                notes.append(f"{label}的索引由 {built[role]} 生成，当前模型不同 / Model differs, rebuild")
            else:
                usable[key] = ident
        # a multimodal search is its whole chain or nothing: a part of it would pass for the result
        if manifest.get("pipeline") == "multimodal" and set(usable) != set(keys):
            names = {library.VL_EMBED: "多模态检索", "image": "图像检索", library.VL_RERANK: "多模态重排"}
            notes += [f"{names[key]}未执行，未选模型 / No model picked" for key in keys if key not in ids]
            raise InputError("；".join(notes))
        if not set(usable) - {"rerank", library.VL_RERANK}:
            raise InputError("；".join(notes))
        for ident in usable.values():
            if ident in srv.catalog.native:
                services.last_use[ident] = time.monotonic()

        async def operation(api):
            services.bind(api, bound, {ident: instances[ident] for ident in usable.values()})
            if library.VL_EMBED in keys:
                mixed, ms = await library.multimodal_search(api, target, query, picture, kind, usable)
                return dict(text=[], images=[], mixed=mixed), ms
            found, ms = dict(text=[], images=[]), {}
            start = time.perf_counter()

            def lap(name):
                nonlocal start
                ms[name], start = round((time.perf_counter()-start)*1000, 1), time.perf_counter()

            if "query_embedding" in usable:
                vector = (await api.embed("query", [query]))[0]
                limit = library.RERANK_CANDIDATES if "rerank" in usable else library.TOP_TEXT
                found["text"] = library.nearest(chunks, text_matrix, vector, limit)
                lap("text")
            if "rerank" in usable and found["text"]:
                rows = found["text"]
                ranked = await api.scored(query, [row["text"] for row in rows], len(rows))
                found["text"] = [dict(rows[i], recall=rows[i]["score"],
                                      score=rows[i]["score"] if score is None else round(float(score), 4))
                                 for i, score in ranked[:library.TOP_TEXT]]
                lap("rerank")
            if "image" in usable:
                reply = await api.native[kind].infer(*(([query], []) if picture is None else ([], [picture])))
                vector = reply["text" if picture is None else "image"][0]
                found["images"] = library.nearest(pictures, image_matrix, vector, library.TOP_IMAGES)
                lap("image")
            return found, ms

        used = {ident: instances[ident] for ident in usable.values()}
        try:
            found, ms = asyncio.run(office(srv.mode, config, operation))
        except InputError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise InputError("服务已停止或已更换，请重试 / Service changed: "+type(exc).__name__) from exc
        # what a replaced service answered is not passed off as this search's result
        try:
            unchanged = same_instances(asyncio.run(services.observe(tuple(used))), used)
        except Exception:
            unchanged = False
        if not unchanged:
            raise InputError("服务已更换，请重试 / Service changed")
        return self.respond(200, notes=notes, ms=ms, gen=target.gen, **found)

    def prepare_task(self, session, data):
        srv, prepare = self.server, self.path != "/preview"
        desk = srv.desk
        # vl: the multimodal models picked in 01, for a multimodal library
        if set(data) - {"vl"} != {"route", "kind", "modality", "index"} | ({"services"} if prepare else set()):
            raise InputError("无效准备参数 / Invalid preparation fields")
        kind, mode, index, route = (data[k] for k in ("kind", "modality", "index", "route"))
        if not isinstance(kind, str) or kind not in ROUTE_KEYS:
            raise InputError("无效任务 / Invalid task")
        if not desk.slot.acquire(blocking=False):
            raise BlockingIOError
        session.busy = True
        try:
            services = srv.services
            config, metadata = services.catalog.select(route, data)
            fixed = follow_library(services.catalog, session, kind, index, metadata, data.get("vl"))
            ids, unsupported = services.plan(route, kind, mode, fixed)
            check_index(session, kind, index, metadata)
            observed = asyncio.run(services.observe(ids))
            items = [services.public(id, observed[id]) for id in ids]
            if not prepare:
                return self.respond(200, services=items, unsupported=unsupported, can_start=False)
            if data["services"] != list(ids):
                raise InputError("服务选择已变化，请重新预览 / Confirm exact service selection")
            if unsupported:
                raise InputError("模型服务不可用 / Unsupported service")
            now = time.monotonic()
            instances = {id: inode for id, (_, inode) in observed.items()}
            saved = session.prepared.get(kind)
            if (self.path == "/prepare" and saved and saved["services"] is services and saved["route"] == route
                    and saved["modality"] == mode and saved["index"] == index and saved["until"] > now
                    and same_instances(observed, saved["instances"])):
                return self.respond(200, **dict(saved["public"], ttl=max(0, saved["until"]-now)), reused=True)
            if not same_instances(observed, instances):
                session.prepared.pop(kind, None)
                raise InputError("服务未就绪 / Start or repair the selected services first")
            if ids:
                self.quota(session)
            if self.path == "/prepare":
                session.prepared.pop(kind, None)
            services.lease(ids)

            async def warm(api):
                services.bind(api, dict(route, **fixed), ids)
                return await asyncio.wait_for(exercise(api, session.root, kind, mode, index), 150)

            try:
                chain = asyncio.run(office(srv.mode, config, warm))
            except (OSError, ImportError, RuntimeError, ValueError, TypeError, IndexError, KeyError) as exc:
                raise InputError("链路失败 / Chain failed: "+reason(exc)) from exc
            if not same_instances(asyncio.run(services.observe(ids)), instances):
                raise InputError("服务已变化 / Service changed")
            if self.path == "/trial":
                return self.respond(200, services=items, chain=chain)
            until = time.monotonic()+TTL
            public = dict(services=items, results=[], chain=chain, token=secrets.token_urlsafe(24), ttl=TTL)
            session.prepared[kind] = dict(token=public["token"], route=route, modality=mode, index=index,
                                          until=until, services=services, instances=instances, config=config,
                                          fixed=fixed,
                                          metadata=metadata, public=public)
            return self.respond(200, **public, reused=False)
        finally:
            srv.services.release()
            session.busy = False
            desk.slot.release()

    def do_POST(self):
        if not self.permitted():
            return
        if self.operator and not local_request(self.headers, True):
            return self.respond(403, error="仅允许同源 SSH 操作 / Local same-origin requests only")
        if self.path not in ("/session", "/service", "/deployment", "/preview", "/trial", "/prepare", "/start", "/poll",
                             "/stop", "/refresh", "/export", "/sampling", "/upload", "/library", "/board", "/record",
                             "/tts", "/maintenance"):
            return self.send(404)
        if self.headers.get_content_type() != "application/json":
            return self.send(415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= {"/start": 7000000, "/upload": 5600000, "/library": 5600000, "/board": 32000}.get(self.path, 2048):
                return self.send(413)
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            return self.work(data)
        except library.Conflict as exc:
            return self.respond(409, error=str(exc))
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
    parser.add_argument("--extra-root", type=Path, help="Stand-alone models and the PP-OCRv5 server IR")
    parser.add_argument("--max-concurrency", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--workspaces", type=Path, default=Path(".local/workspaces"))
    parser.add_argument("--operator-socket", type=Path, help="Private Unix socket for SSH operators")
    parser.add_argument("--broker-socket", type=Path, help="Optional private fixed-project container broker")
    parser.add_argument("--site", type=Path, help="JSON describing this machine; defaults to P1")
    parser.add_argument("--access-file", type=Path, help="Optional file holding an access token")
    args = parser.parse_args()
    if args.site:
        site_info.load(args.site)
    # A service stop must still unlink the operator socket and stop native models.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.mode = args.mode
        server.desk = Workbench(args.workspaces, args.max_concurrency)
        server.desk.results = args.workspaces.parent/"probe-results.jsonl"
        server.desk.history = args.workspaces.parent/"task-history"
        server.desk.samples = args.samples
        testdata.UPLOADS = args.workspaces.parent/"testdata"
        server.libraries = args.workspaces.parent/"libraries"
        server.boards = args.workspaces.parent/"boards.json"
        server.datasets = args.workspaces.resolve().parent.parent/"datasets"
        server.builder = library.Builder()
        library.STORE.startup(server.libraries)
        server.report, server.samples = args.report, args.samples
        server.export_lock = threading.Lock()
        server.config = {} if args.mode == "demo" else tomllib.loads(args.config.read_text("utf-8-sig"))
        if server.config.get("ocr", {}).get("charset"):
            server.config["ocr"]["charset"] = str((args.config.parent / server.config["ocr"]["charset"]).resolve())
        server.chart = {name: Path(name[1:]).read_bytes() for name in ("/chart.js", "/chart.css")}
        server.javascript = Path("workbench.js").read_bytes()
        server.deployment_js = Path("deployment.js").read_bytes()
        server.library_js = Path("library.js").read_bytes()
        server.load_js = Path("load.js").read_bytes()
        server.args = args
        server.access = args.access_file
        server.profile = profile(args.mode, server.config, args.weights)
        server.catalog = Catalog(args, server.config, server.profile)
        server.config = server.catalog.config  # a site may name another answer model
        from native_pool import Pool
        server.pool = Pool()
        server.services = Services(server.catalog, server.pool)
        server.health, server.health_time, server.health_lock = None, 0, threading.Lock()
        server.page = page_bytes(server)
        server.page = server.page.replace(b"{{report}}", str(bool(args.report)).lower().encode())
        server.page = server.page.replace(b"{{samples}}", str(bool(args.samples)).lower().encode())
        with operator_socket(args.operator_socket, server, Handler):
            stopping = threading.Event()
            cleaner = threading.Thread(target=cleanup_idle, args=(server, stopping), daemon=True)
            cleaner.start()
            if server.samples:
                threading.Thread(target=mark_busy, args=(server, stopping), daemon=True).start()
            try:
                server.serve_forever()
            finally:
                stopping.set()
                cleaner.join()
                server.pool.close()
