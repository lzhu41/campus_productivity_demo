"""Read-only P1 service observations and session preparation contracts."""
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from campus import Trace, stage
from catalog import LLM
from deployment_config import Broker, MTP_REASON, defaults
from ingest import InputError
from probe import warm_model
from routing import ROLES, endpoint, freeze


TTL = 900
ROUTE_KEYS = dict(build=("doc",), ask=(*LLM, "query_embedding", "rerank"),
                  bench=(*LLM, "query_embedding", "rerank"))
PATHS = dict(doc="/v3/embeddings", query_embedding="/v3/embeddings", rerank="/v3/rerank",
             asr="/v3/audio/transcriptions", det="/v2/models/ppocrv5_det/infer",
             rec="/v2/models/ppocrv5_rec/infer", answer="/v1/chat/completions")


def modality(kind, data):
    if kind == "build":
        if data.get("sample") is True:
            return "sample"
        names = data.get("files")
        if not isinstance(names, list) or not 1 <= len(names) <= 4:
            raise InputError("请选择离线输入 / Select offline input")
        try:
            return "ocr" if any(Path(f["name"]).suffix.lower() not in (".txt", ".md")
                                for f in names) else "text"
        except (TypeError, KeyError) as exc:
            raise InputError("文件字段无效 / Invalid files") from exc
    return "audio" if "wav" in data else "text"


def listener_ids():
    """Docker loopback port publications on P1 are recreated with a new socket."""
    try:
        rows = Path("/proc/net/tcp").read_text().splitlines()[1:]
    except OSError:
        return None
    return {int(r[1].split(":")[1], 16): r[9] for row in rows if (r := row.split())
            and r[1].startswith("0100007F:") and r[3] == "0A" and r[9] != "0"}


@dataclass(frozen=True)
class Service:
    id: str
    key: str
    device: str
    url: str
    model: str
    profile: tuple

    @property
    def port(self):
        return urlsplit(self.url).port

    def public(self, state):
        u = urlsplit(self.url)
        host = u.hostname
        if host and ":" in host:
            host = f"[{host}]"
        clean = urlunsplit((u.scheme, f"{host}:{u.port}", u.path, "", "")) if host else ""
        return dict(id=self.id, name=self.id, node="P1", device=self.device, url=clean,
                    model=self.profile[0], precision=self.profile[1], framework=self.profile[4],
                    roles=list(LLM if self.key == "answer" else (self.key,)), state=state)

    async def observe(self, client, listeners):
        import httpx
        u = urlsplit(self.url)
        base = f"{u.scheme}://{u.hostname}:{u.port}"
        identity = listeners.get(self.port) if listeners is not None else None
        try:
            if self.key == "answer":
                path = u.path.removesuffix("/chat/completions") + "/models"
                ready = await client.get(base+"/health")
            else:
                path = u.path.removesuffix("/infer") if self.key in ("det", "rec") else "/v3/models"
                ready = await client.get(base+"/v2/health/ready")
            ready.raise_for_status()
            response = (await client.get(base+path)).raise_for_status().json()
            if self.key in ("det", "rec"):
                valid = response["name"] == self.model
            else:
                valid = any(row["id"] == self.model for row in response["data"])
            return ("online" if valid else "fault", identity)
        except httpx.ConnectError:
            return ("stopped" if listeners is not None and identity is None else "fault", identity)
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return ("fault", identity)


class Services:
    def __init__(self, catalog, pool=None):
        self.items = {}
        self.catalog = catalog
        self.pool = pool
        self.warms = {}
        self.active = ()
        self.warming = None
        self.last_use = {}
        self.owned = {}
        self.broker_state = {}
        socket = getattr(catalog.args, "broker_socket", None)
        self.broker = Broker(socket) if socket else None
        if catalog.args.mode == "demo":
            return
        variants = [(key, device) for key in ROLES for device in catalog.remote[key]]
        if catalog.args.mode == "external":
            variants.append(("answer", "B70"))
        for key, device in variants:
            route = dict(catalog.baseline, **{key: device})
            config = freeze(catalog.config, catalog.remote, route, catalog.args.uhd_port_offset)
            target, field = (config["llm"], "url") if key == "answer" else endpoint(config, key)
            url = urlsplit(target.get(field, ""))
            # This management view is P1 loopback only, not a general endpoint proxy.
            if (url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port
                    or url.path != PATHS[key]):
                continue
            model = ("ppocrv5_"+key) if key in ("det", "rec") else target["model"]
            ident = "B70/vLLM" if key == "answer" else f"{device}/OVMS/{ROLES[key]}"
            self.items[ident] = Service(ident, key, device, url.geturl(), model,
                                        tuple(catalog.options[key][device]["profile"]))
            if self.broker:
                extra = key == "query_embedding" and device in catalog.combined
                role, port = catalog.owned[key, ("extra:" if extra else "owned:")+device]
                ident = "managed/"+role
                self.owned[ident] = role
                self.items[ident] = Service(ident, key, device, f"http://127.0.0.1:{port}"+url.path, model,
                                            tuple(catalog.options[key][device]["profile"]))
        for ident, (_, _, kind) in catalog.native.items():
            key = "doc" if kind == "embedding" else kind
            option = catalog.options[key][ident]
            self.items[ident] = Service(ident, key, option["device"], "", option["profile"][0],
                                        tuple(option["profile"]))

    def logical(self, observations, operator):
        groups = {}
        for ident in self.items:
            row = self.public(ident, observations[ident], operator)
            group = groups.setdefault(row["logical_id"], dict(
                id=row["logical_id"], model=row["model"], precision=row["precision"],
                framework=row["framework"], device=row["device"], roles=[], instances=[]))
            group["instances"].append(row)
            group["roles"].extend(k for k in row["roles"] if k not in group["roles"])
        for group in groups.values():
            instances = group["instances"]
            states = {i["state"] for i in instances}
            group["state"] = next(s for s in ("online", "loading", "fault", "stopped") if s in states)
            group["busy"] = any(i["busy"] for i in instances)
        return list(groups.values())

    def public(self, ident, observation, operator):
        state, instance = observation
        item = self.items[ident]
        result = item.public(state)
        native = ident in self.catalog.native
        owned = ident in self.owned
        managed = native or owned
        reason = "外部共享实例 · 不可启停或改参，请在操作者入口选择独立托管项"
        info = {}
        choice = item.device
        if native:
            choice = ident
            info = self.pool.state(ident)
            for key in ("url", "start_ms", "load_ms", "error"):
                result[key] = info.get(key)
            if info["state"] != "online" or (state != "fault" and instance != info["instance"]):
                result["state"] = info["state"] if info["state"] != "online" else "loading"
            result["name"] = ("Runtime" if item.key in ("det", "rec") else "GenAI")+" · "+ident
            if item.key == "doc":
                result["roles"] = ["doc", "query_embedding"]
            reason = "" if operator else "仅 SSH 操作者可启停 / Operator only"
        elif owned:
            choice = "owned:"+item.device
            info = self.broker_state.get(self.owned[ident], {})
            managed = info.get("enabled", False)
            result.update(name="托管 · "+self.owned[ident], start_ms=info.get("start_ms"),
                          error=info.get("error"))
            reason = info.get("reason") or ("" if operator else "请用 SSH 操作者入口启动独立服务")
            if not info:
                reason = "代理不可用 · 请联系操作者 / Broker unavailable"
        if not native and item.device in self.catalog.combined:
            if item.key == "doc":
                result["roles"] = ["doc", "query_embedding"]
            elif item.key == "query_embedding":
                choice = ("extra:" if owned else "legacy:")+item.device
        result["logical_id"] = " · ".join(result[k] for k in ("model", "precision", "framework", "device"))
        if item.device in ("CPU", "B70"):
            result.update(defaults=defaults(item.device), settings=info.get("affinity") if native else info.get("settings"),
                          cpus=info.get("cpus") or [], verified=bool(info.get("verified") and state == "online"))
            if item.device == "B70":
                result["mtp_reason"] = MTP_REASON
                if not owned and state == "online" and self.broker_state.get("external_b70"):
                    result["settings"] = self.broker_state["external_b70"]["settings"]
                    result["verified"] = self.broker_state["external_b70"]["verified"]
        warm = self.warms.get(ident)
        valid = bool(warm and warm["instance"] == instance and state == "online"
                     and warm["until"] > time.monotonic())
        result.update(choice=choice, managed=managed, reason=reason, owned=owned,
                      warmed=valid and warm["ok"], busy=ident in self.active, warming=self.warming == ident,
                      warm_ms=warm["ms"] if valid else None, internal_ms=warm["internal_ms"] if valid else None)
        if valid and warm["error"]:
            result["error"] = warm["error"]
        return result

    def lease(self, ids):
        self.active = ids
        for ident in ids:
            if ident in self.catalog.native:
                self.last_use[ident] = time.monotonic()

    def release(self):
        self.active = ()
        self.warming = None

    def bind(self, api, route, ids):
        api.assets = self.catalog.args.weights
        for key, ident in route.items():
            if ident in ids and ident in self.catalog.native:
                self.pool.bind(api, "query" if key == "query_embedding" else key, ident)

    def resolve(self, key, choice):
        if choice in self.catalog.native:
            return choice
        if (key, choice) in self.catalog.owned:
            return "managed/"+self.catalog.owned[key, choice][0]
        if key == "query_embedding":
            if choice in self.catalog.combined:
                key = "doc"
            choice = choice.removeprefix("legacy:")
        return "B70/vLLM" if key in LLM else f"{choice}/OVMS/{ROLES[key]}"

    async def observe(self, chosen):
        if not chosen:
            return {}
        import httpx
        owned = {}
        if self.broker and any(ident in self.owned for ident in chosen):
            try:
                owned = (await asyncio.to_thread(self.broker.request, "list"))["items"]
            except InputError:
                owned = {}
            self.broker_state = owned

        async def one(ident):
            if ident in self.owned:
                managed = owned.get(self.owned[ident], {})
                if managed.get("state") != "online":
                    return managed.get("state", "fault"), None
                if not managed.get("instance") or not managed.get("verified"):
                    return "fault", None
                state, socket_id = await self.items[ident].observe(client, before)
                if not socket_id:
                    return "fault", None
                return state, (socket_id, managed["instance"])
            if ident not in self.catalog.native:
                return await self.items[ident].observe(client, before)
            info = self.pool.state(ident)
            if info["state"] == "online" and not await asyncio.to_thread(self.pool.check, ident):
                return "fault", None
            return info["state"], info["instance"]

        before = listener_ids()
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            results = await asyncio.gather(*(one(id) for id in chosen))
        after = listener_ids()
        return {id: (state, inode) if id in self.catalog.native or state != "online" or before == after or
                (before is not None and after is not None and
                 before.get(self.items[id].port) == after.get(self.items[id].port))
                else ("fault", None) for id, (state, inode) in zip(chosen, results)}

    def plan(self, route, kind, mode):
        if (kind not in ROUTE_KEYS or mode not in
                (("text", "ocr", "sample") if kind == "build" else ("text", "audio"))):
            raise InputError("任务类型或输入模态无效 / Invalid task or modality")
        keys = list(ROUTE_KEYS[kind])
        if mode == "ocr":
            keys += ["det", "rec"]
        if mode == "audio":
            keys += ["asr"]
        chosen, unsupported = [], []
        for key in keys:
            device = route[key]
            if not self.catalog.options[key][device]["model"]:
                if key in ("det", "rec", "asr"):
                    unsupported.append(key)
                continue
            id = self.resolve(key, device)
            if id not in self.items:
                unsupported.append(key)
            elif id not in chosen:
                chosen.append(id)
        return tuple(chosen), unsupported

    async def warm(self, api, ident, instance):
        import httpx
        trace = Trace()
        key = self.items[ident].key
        self.warming = ident
        error = None
        try:
            with stage(trace, key):
                await asyncio.wait_for(warm_model(api, key, api.assets, trace), 35)
            if (await self.observe((ident,)))[ident] != ("online", instance):
                error = "Service changed"
        except (httpx.HTTPError, TimeoutError, ValueError, RuntimeError, OSError, KeyError,
                TypeError, IndexError, ImportError) as exc:
            error = type(exc).__name__
        self.warms[ident] = dict(instance=instance, until=time.monotonic()+TTL, ok=error is None,
                                 ms=trace[key], internal_ms=trace.internal.get(key), error=error)
        if error:
            raise InputError("服务预热失败 / Warmup failed: "+error)
        return trace[key]
