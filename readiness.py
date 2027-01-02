"""Read-only P1 service observations and session preparation contracts."""
import asyncio
import time
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from campus import Trace, stage
import extra_models
from monitor import process_memory
import ovms_extra
import vllm_pooling
import bline
import igpu_llm
from catalog import LLM
from deployment_config import Broker, MTP_REASON, defaults
from ingest import InputError
from probe import warm_model
from routing import ROLES, endpoint, freeze
from site_info import SITE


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
    graphs: tuple = ()  # names that must each answer, for a multimodal model in OVMS

    @property
    def port(self):
        return urlsplit(self.url).port

    def public(self, state):
        u = urlsplit(self.url)
        host = u.hostname
        if host and ":" in host:
            host = f"[{host}]"
        clean = urlunsplit((u.scheme, f"{host}:{u.port}", u.path, "", "")) if host else ""
        return dict(id=self.id, name=self.id, node=SITE["name"], device=self.device, url=clean,
                    model=self.profile[0], precision=self.profile[1], framework=self.profile[4],
                    roles=list(LLM if self.key == "answer" else (self.key,)), state=state)

    async def observe(self, client, listeners, headers=None):
        import httpx
        u = urlsplit(self.url)
        base = f"{u.scheme}://{u.hostname}:{u.port}"
        identity = listeners.get(self.port) if listeners is not None else None
        try:
            if self.key in vllm_pooling.KINDS:
                path = "/v1/models"
                ready = await client.get(base+"/health")
            elif self.key == "answer":
                path = u.path.removesuffix("/chat/completions") + "/models"
                ready = await client.get(base+("/v2/health/ready" if SITE["llm_local"] or path.startswith("/v3/") else "/health"))
            else:
                path = u.path.removesuffix("/infer") if u.path.endswith("/infer") else "/v3/models"
                ready = await client.get(base+"/v2/health/ready")
            ready.raise_for_status()
            response = (await client.get(base+path, headers=headers)).raise_for_status().json()
            for name in self.graphs:
                other = (await client.get(f"{base}/v2/models/{name}", headers=headers)).raise_for_status().json()
                if other["name"] != name:
                    return ("fault", identity)
            if u.path.endswith("/infer"):
                valid = response["name"] == self.model
            else:
                valid = any(row["id"] == self.model for row in response["data"])
            return ("online" if valid else "fault", identity)
        except httpx.ReadTimeout:
            return ("busy", identity)  # Services decides, from what it saw before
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
        self.managed = {}
        self.broker_state = {}
        self.answered = {}  # identity each service had when it last answered
        socket = getattr(catalog.args, "broker_socket", None)
        self.broker = Broker(socket) if socket else None
        if catalog.args.mode == "demo":
            return
        variants = [(key, device) for key in ROLES for device in catalog.remote[key]]
        if catalog.args.mode == "external" and "B70" in catalog.remote.get("answer", ("B70",)):
            variants.append(("answer", "B70"))
        for key, device in variants:
            # A combined query shares the document endpoint and has no service of its own.
            if key == "query_embedding" and device in catalog.combined:
                continue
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
            if self.broker and key != "query_embedding" and not (key == "answer" and SITE["llm_remote"]):
                llm = "UHD770/llm" if SITE["llm_local"] else "B70/llm"
                self.managed[ident] = llm if key == "answer" else f"{device}/{key}"
        option = catalog.options.get("answer", {}).get(bline.IDENT)
        if option:
            self.items[bline.IDENT] = Service(bline.IDENT, "answer", "B70",
                                              bline.config(catalog.args.weights.resolve())["url"], bline.MODEL,
                                              tuple(option["profile"]))
            if self.broker:
                self.managed[bline.IDENT] = bline.BROKER
        for role, item in igpu_llm.VARIANTS.items():
            ident = igpu_llm.ident(role)
            option = catalog.options.get("answer", {}).get(ident)
            if option:
                self.items[ident] = Service(ident, "answer", "UHD770", igpu_llm.config(role)["url"], item.served,
                                            tuple(option["profile"]))
                if self.broker:
                    self.managed[ident] = "UHD770/"+role
        for ident, option in catalog.extra.items():
            if ident in catalog.native or ident in catalog.ovms:
                continue
            self.items[ident] = Service(ident, option["key"], option["device"], vllm_pooling.url(option["key"]),
                                        option["profile"][0], tuple(option["profile"]))
            if self.broker:
                self.managed[ident] = "B70/"+option["key"]
        for ident, (name, device) in catalog.ovms.items():
            variant = ovms_extra.VARIANTS[name]
            option = catalog.extra.get(ident) or catalog.options[variant.key][ident]
            self.items[ident] = Service(ident, variant.key, device, ovms_extra.url(name, device), variant.model,
                                        tuple(option["profile"]),
                                        tuple(ovms_extra.graph_name(name, g) for g in variant.graphs))
            if self.broker:
                self.managed[ident] = f"{device}/{name}"
        for ident, (_, _, kind) in catalog.native.items():
            key = "doc" if kind == "embedding" else kind
            option = catalog.extra.get(ident) or catalog.options[key][ident]
            self.items[ident] = Service(ident, key, option["device"], "", option["profile"][0],
                                        tuple(option["profile"]))

    def device(self, ident):
        """The kind of settings a service takes; a local LLM occupies the B70 slot."""
        # The two large engines on the B70 have their launch settings; a small model on a B70,
        # which card it goes on. A graph on the iGPU takes none.
        if ident == bline.IDENT:
            return "BLINE"
        if ident == "B70/vLLM" and SITE["llm_local"]:
            return "UHD770"
        if self.items[ident].device == "B70" and self.items[ident].key != "answer":
            native = self.catalog.native.get(ident)
            # PaddleOCR-VL's official pipeline on the B70 asks the vLLM service, which has the card
            return "CARD" if not native or str(native[1]).startswith("GPU") else "UHD770"
        return self.items[ident].device

    def cards(self, ident):
        """How many B70 cards a small model may be placed on; none where it has no choice."""
        return len(self.catalog.cards) if self.device(ident) == "CARD" and len(self.catalog.cards) > 1 else 0

    def rows(self, observations):
        return [self.public(ident, observations[ident]) for ident in self.items]

    def public(self, ident, observation):
        state, instance = observation
        item = self.items[ident]
        result = item.public(state)
        if self.catalog.extra.get(ident, {}).get("pictures"):
            result["pictures"] = True
        weight = item.profile[3]
        result["size_gb"] = weight if isinstance(weight, (int, float)) and weight > 0 else None
        result["memory"] = None
        native = ident in self.catalog.native
        managed, reason, info, choice = native, "", {}, item.device
        if native:
            choice = ident
            info = self.pool.state(ident)
            if info.get("pid"):
                try:  # the official pipeline runs in a child of the service process
                    children = Path(f"/proc/{info['pid']}/task/{info['pid']}/children").read_text().split()
                except OSError:
                    children = []
                result["memory"] = process_memory([info["pid"], *map(int, children)])
            for key in ("url", "start_ms", "load_ms", "error"):
                result[key] = info.get(key)
            if info["state"] != "online" or (state != "fault" and instance != info["instance"]):
                result["state"] = info["state"] if info["state"] != "online" else "loading"
            result["name"] = ("Runtime" if item.key in ("det", "rec") or ident in self.catalog.extra
                              and ident.split(":")[0] not in extra_models.GENAI else "GenAI")+" · "+ident
            if item.key == "doc":
                result["roles"] = ["doc", "query_embedding"]
        elif ident in self.managed:
            info = self.broker_state.get(self.managed[ident], {})
            managed = info.get("enabled", False)
            # no verdict: the broker is out of reach, or busy with this very unit
            if not info or not managed and info.get("state") == "loading":
                result["unknown"] = True
            if ident in self.catalog.extra or ident in self.catalog.ovms or ident == bline.IDENT or igpu_llm.role_of(ident):
                choice = ident
            reason = info.get("reason") or ("" if info else "代理不可用，无法启停 / Broker unavailable")
            result.update(start_ms=info.get("start_ms"), memory=info.get("memory"))
            if result["state"] == "fault" and info.get("reason"):
                result["error"] = info["reason"]
        else:
            reason = ("由 Core 13700+1xB70 提供 / Served by Core 13700+1xB70" if ident == "B70/vLLM" and SITE["llm_remote"]
                      else "非本工作台管理的服务 / Not managed here")
        if not native and item.key == "doc" and item.device in self.catalog.combined:
            result["roles"] = ["doc", "query_embedding"]
        if ident == "B70/vLLM" and SITE["llm_local"]:
            result["name"] = "UHD770/OVMS/llm"
        if self.device(ident) in ("CPU", "B70", "BLINE"):
            result.update(defaults=defaults(self.device(ident)), settings=info.get("affinity") if native else info.get("settings"),
                          engine=self.device(ident), cpus=info.get("cpus") or [], verified=bool(info.get("verified") and state == "online"))
            if self.device(ident) == "B70":
                result["mtp_reason"] = MTP_REASON
        if item.key in vllm_pooling.KINDS:  # fixed by the broker, not a setting of the page
            result["memory_share"] = vllm_pooling.MODELS[item.key][2]
        if self.cards(ident):  # where it runs, and how many cards the page may choose from
            result["cards"] = self.cards(ident)
            placed = (info.get("affinity") if native else info.get("settings")) or {}
            result["card"] = placed.get("card", 0) if result["state"] != "stopped" else None
        warm = self.warms.get(ident)
        valid = bool(warm and warm["instance"] == instance and state == "online"
                     and warm["until"] > time.monotonic())
        result.update(choice=choice, managed=managed, reason=reason,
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
                if ident == "ocr_vl:CPU":  # every page it reads names its recogniser
                    api.native[key] = replace(api.native[key], extra=self.recogniser(route))
            elif ident in ids and ident in self.catalog.ovms:
                self.bind_ovms(api, key, ident)
            elif ident in ids and key in vllm_pooling.KINDS:
                api.native[key] = vllm_pooling.Client(api.client, key)
            # the multimodal models, vLLM or Runtime, also stand in for the online chain's two
            if ident in ids and key == vllm_pooling.VL_EMBED and key in api.native:
                api.native["query"], api.model = api.native[key], vllm_pooling.MODELS[key][0]
                api.config = dict(api.config, query=dict(api.config.get("query", {}), prefix=""))
            elif ident in ids and key == vllm_pooling.VL_RERANK and key in api.native:
                api.native["rerank"] = api.native[key]

    def recogniser(self, route):
        """Where the VL layout process sends its recognition: the service this call names, else
        whichever is there."""
        vllm = "B70/vLLM/ocrvl"
        url = self.pool.upstream("ocrvl_ov:UHD770")
        if vllm in self.items and (route.get("vllm_ocrvl") or not url):
            return dict(rec_url=self.items[vllm].url, concurrency=16)
        return dict(rec_url=url, concurrency=1)

    def bind_ovms(self, api, key, ident):
        name, device = self.catalog.ovms[ident]
        if key == "asr":  # the chain posts audio to the configured address
            api.config = dict(api.config, asr=dict(api.config["asr"], url=self.items[ident].url,
                                                   model=ovms_extra.VARIANTS[name].model))
            return
        if key in ("det", "rec"):
            api.config = dict(api.config, ocr=dict(api.config["ocr"], **{key: self.items[ident].url}))
            return
        api.native[key] = ovms_extra.Client(api.client, name, device, self.catalog.args.weights.resolve())

    def resolve(self, key, choice):
        if choice in self.catalog.native or choice in self.catalog.ovms or choice == bline.IDENT or igpu_llm.role_of(choice):
            return choice
        if key == "query_embedding" and choice in self.catalog.combined:
            key = "doc"
        return "B70/vLLM" if key in LLM else f"{choice}/OVMS/{ROLES[key]}"

    def settle(self, ident, state, identity):
        """A service at full load answers its probe late. The same one that answered before is
        still online; anything else that stays silent is a fault."""
        known = all(identity) if isinstance(identity, tuple) else bool(identity)
        if state == "busy":
            return "online" if known and self.answered.get(ident) == identity else "fault"
        if state == "online" and known:
            self.answered[ident] = identity
        else:  # said to be faulty or stopped: what it answered before no longer counts
            self.answered.pop(ident, None)
        return state

    async def observe(self, chosen):
        if not chosen:
            return {}
        import httpx
        states = {}
        if self.broker and any(ident in self.managed for ident in chosen):
            try:
                states = (await asyncio.to_thread(self.broker.request, "list"))["items"]
            except InputError:
                states = {}
            self.broker_state = states

        def see(ident):
            if ident != bline.IDENT:
                return self.items[ident].observe(client, before)
            key = bline.key_file(self.catalog.args.weights.resolve())
            return self.items[ident].observe(client, before, bline.headers(key))

        async def one(ident):
            managed = states.get(self.managed.get(ident), {})
            # Without a broker verdict the endpoint itself is still observed.
            if managed and not managed.get("foreign"):
                if managed.get("state") != "online":
                    self.answered.pop(ident, None)
                    return managed.get("state", "fault"), None
                state, socket_id = await see(ident)
                state = self.settle(ident, state, (socket_id, managed.get("instance")))
                if not socket_id or not managed.get("instance"):
                    return "fault", None
                return state, (socket_id, managed["instance"])
            if ident not in self.catalog.native:
                state, socket_id = await see(ident)
                return self.settle(ident, state, socket_id), socket_id
            info = self.pool.state(ident)
            if info["state"] == "online" and not await asyncio.to_thread(self.pool.check, ident):
                return "fault", None
            return info["state"], info["instance"]

        before = listener_ids()
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            results = await asyncio.gather(*(one(id) for id in chosen))
        after = listener_ids()
        found = {id: (state, inode) if id in self.catalog.native or state != "online" or before == after or
                (before is not None and after is not None and
                 before.get(self.items[id].port) == after.get(self.items[id].port))
                else ("fault", None) for id, (state, inode) in zip(chosen, results)}
        for ident, (state, instance) in found.items():
            if ident in self.catalog.ovms and self.items[ident].graphs:
                name, device = self.catalog.ovms[ident]
                lost = ovms_extra.missing(self.catalog.args.weights.resolve(), name, device)
                if lost and state == "online":
                    found[ident] = state, instance = "fault", None
                ovms_extra.observed(name, device, instance if state == "online" else None)
        return found

    def plan(self, route, kind, mode, fixed=None):
        """fixed = {multimodal key: service} takes the places of query embedding and rerank."""
        swap = dict(query_embedding=vllm_pooling.VL_EMBED, rerank=vllm_pooling.VL_RERANK) if fixed else {}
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
            if key in swap:
                ident = fixed[swap[key]]
                if ident in self.items:
                    chosen.append(ident)
                else:
                    unsupported.append(key)
                continue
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
                # no picture on an NPU: compiling its vision graph takes minutes and once left 358H unreachable
                await asyncio.wait_for(warm_model(api, key, api.assets, trace, not ident.endswith(":NPU")), 35)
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
