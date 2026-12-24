"""Operator-owned model inventory. Only opaque choices and profiles cross HTTP."""
import asyncio
import time
from importlib.metadata import PackageNotFoundError, version
from copy import deepcopy
from urllib.parse import urlsplit

from ingest import InputError
from ir_worker import Worker
from routing import devices, endpoint, freeze


LLM = ("plan", "terms", "answer")
TOOLS = ("calendar", "index", "recall")
BGE = {"bge-large-zh-v1.5": ("doc", "query_embedding"),
       "bge-reranker-base": ("rerank",), "bge-reranker-large": ("rerank",)}


def service(client, cfg, key):
    if key in LLM:
        target = cfg["llm"]
        url = target["url"].removesuffix("/chat/completions") + "/models"
    else:
        target, field = endpoint(cfg, key)
        parts = urlsplit(target[field])
        if key in ("det", "rec"):
            response = client.get(target[field].removesuffix("/infer")).raise_for_status().json()
            return response["name"] == "ppocrv5_"+key
        url = f"{parts.scheme}://{parts.netloc}/v3/models"
    return any(item["id"] == target["model"] for item in client.get(url).raise_for_status().json()["data"])


def check(cfg, keys):
    import httpx
    results = {}
    with httpx.Client(timeout=3, trust_env=False) as client:
        for key in keys:
            shared = "llm" if key in LLM else key
            if shared not in results:
                try:
                    results[shared] = service(client, cfg, key)
                except (httpx.HTTPError, KeyError, TypeError, ValueError):
                    results[shared] = False
            results[key] = results[shared]
    return results


def hardware():
    import openvino as ov
    core = ov.Core()
    targets = {"CPU": "CPU"}
    for device in core.available_devices:
        if (device.startswith("GPU") and "UHD Graphics 770" in core.get_property(device, "FULL_DEVICE_NAME")
                and core.get_property(device, "GPU_DEVICE_ID") == "0xa780"):
            targets["UHD770"] = device
    return targets


class Catalog:
    def __init__(self, args, config, profile):
        self.args, self.config, self.profile = args, config, profile
        self.remote = devices(args.mode, config, args.weights, args.uhd_port_offset)
        self.options = {k: {} for k in self.remote}
        self.native = {}
        self.inventory = {}
        self.baseline = {k: v[0] for k, v in self.remote.items()}
        for device in ("baseline", "UHD770"):
            route = self.baseline if device == "baseline" else {
                k: v[-1] for k, v in self.remote.items()}
            cfg = freeze(config, self.remote, route, args.uhd_port_offset)
            keys = [k for k, d in route.items() if device == "baseline" or d == device]
            models = [k for k in keys if k not in TOOLS and args.mode != "demo"
                      and (k not in LLM or args.mode == "external")]
            health = check(cfg, models) if models and args.weights else {}
            for k in keys:
                meta = list(profile[k])
                if route[k] == "UHD770":
                    meta[-1] = "Intel UHD 770"
                state = "ready" if health.get(k, True) else "missing"
                self.add(k, route[k], route[k], meta, state, k in models)
        if args.ir_root and args.mode != "demo":
            self.discover(args.ir_root.resolve())
        if args.vl_root:
            for role in ("Embedding", "Reranker"):
                name = f"Qwen3-VL-{role}-2B"
                for folder in args.vl_root.glob(name+"__*"):
                    if folder.is_symlink():
                        continue
                    if any(folder.rglob("*.safetensors")):
                        self.inventory[name+" BF16"] = "不兼容 / VL adapter required"
                    for xml in folder.glob("ir*/q3vl_*/1/model.xml"):
                        suffix = xml.parents[1].name.split("_")[-1]
                        precision = suffix.upper() if suffix in ("w4", "w8", "int8") else "FP16"
                        self.inventory[name+" IR "+precision] = "不兼容 / VL subgraph"
        self.inventory.setdefault("Qwen3.6-27B-AWQ", "未部署 / No service")
        self.inventory.setdefault("BAAI/bge-reranker-v2-m3", "未部署 / No service")

    def add(self, key, ident, device, meta, state, model):
        self.options[key][ident] = dict(device=device, profile=meta, state=state, model=model)
        if model:
            title = f"{meta[0]} · {meta[1]}"
            label = {"ready": "就绪 / Ready", "start": "可启动 / On demand",
                     "missing": "未部署 / Endpoint unavailable"}[state]
            if title not in self.inventory or state == "ready" or self.inventory[title].startswith("未部署"):
                self.inventory[title] = label

    def discover(self, root):
        try:
            runtime = version("openvino-genai")
            targets = hardware()
        except (ImportError, PackageNotFoundError):
            targets = {}
        for name, roles in BGE.items():
            if self.args.hf_root and any((self.args.hf_root/name/f).is_file()
                                         for f in ("model.safetensors", "pytorch_model.bin")):
                self.inventory["BAAI/"+name+" · HF"] = "不兼容 / Requires converted IR"
            for precision in ("int8", "fp16"):
                folder = root / name / precision
                if not folder.is_dir():
                    continue
                required = ("openvino_model.xml", "openvino_model.bin", "openvino_tokenizer.xml",
                            "openvino_tokenizer.bin", "config.json")
                if (not targets or folder.resolve() != folder or any(p.is_symlink() for p in folder.iterdir())
                        or not all((folder/f).is_file() for f in required)):
                    self.inventory.setdefault("BAAI/"+name+" · "+precision.upper(), "不兼容 / IR or runtime missing")
                    continue
                for device, target in targets.items():
                    ident = f"{name}:{precision}:{device}"
                    self.native[ident] = (folder, target)
                    for key in roles:
                        meta = list(self.profile[key])
                        meta[0:2] = ["BAAI/"+name, precision.upper()]
                        if name.endswith("-base"):
                            meta[2] = "278,044,931"
                        meta[3:] = [(folder/"openvino_model.bin").stat().st_size/1e9,
                                    "OpenVINO GenAI "+runtime,
                                    "Intel UHD 770" if device == "UHD770" else "Intel Core i7-13700 CPU"]
                        self.add(key, ident, device, meta, "start", True)

    def select(self, route, data):
        if not isinstance(route, dict) or route.keys() != self.options.keys():
            raise InputError("任务配置不完整 / Incomplete selection")
        meta = deepcopy(self.profile)
        remote = self.baseline.copy()
        for k, ident in route.items():
            if not isinstance(ident, str) or ident not in self.options[k]:
                raise InputError("模型已变化，请刷新 / Unknown model")
            meta[k] = self.options[k][ident]["profile"]
            if ident not in self.native:
                remote[k] = ident
        meta["ttft"] = meta["answer"]
        if data.get("kind") != "probe" and meta["doc"][:2] != meta["query_embedding"][:2]:
            raise InputError("文档与查询的模型及精度须一致 / Match embedding models")
        cfg = freeze(self.config, self.remote, remote, self.args.uhd_port_offset)
        return cfg, meta

    async def prepare(self, api, job, stack):
        if job.kind == "probe":
            keys = [job.options["role"]]
        elif job.kind == "build":
            keys = ["det", "rec", "doc"]
        else:
            keys = [*LLM, "query_embedding", "rerank"]
            if job.audio:
                keys.append("asr")
            if job.kind == "pipeline" and job.options["index"] == "sample":
                keys.extend(("doc", "det", "rec"))
        chosen = {k: job.route[k] for k in keys if self.options[k][job.route[k]]["model"]}
        if job.kind == "probe" and not chosen:
            raise InputError("非模型节点 / Not a model")
        remote = [k for k, ident in chosen.items() if ident not in self.native]
        if remote and self.args.weights:
            job.phase = "服务检查 / Preflight"
            start = time.monotonic()
            health = await asyncio.to_thread(check, api.config, remote)
            job.setup["preflight"] = round((time.monotonic()-start)*1000, 3)
            for k in remote:
                if not health[k]:
                    raise InputError(f"{k} 服务不可用 / Endpoint unavailable")
        if self.args.weights:
            api.assets = self.args.weights
        if job.profile["doc"][1] == "FP16":
            api.model += ":FP16"
        loaded = {}
        for k, ident in chosen.items():
            if ident not in self.native:
                continue
            if job.cancel.is_set():
                raise InterruptedError
            job.phase = "加载 / Loading · "+k
            if ident not in loaded:
                start = time.monotonic()
                worker = Worker()
                stack.push_async_callback(worker.close)
                await worker.start(*self.native[ident], k == "rerank")
                loaded[ident] = worker
                job.setup[k] = round((time.monotonic()-start)*1000, 3)
            api.native["query" if k == "query_embedding" else k] = loaded[ident]
        job.phase = "执行 / Inference"
