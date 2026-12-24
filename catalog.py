"""Operator-owned model inventory. Only opaque choices and profiles cross HTTP."""
from importlib.metadata import PackageNotFoundError, version
from copy import deepcopy
from urllib.parse import urlsplit
from deployment_config import managed_target

from ingest import InputError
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
        self.owned = {}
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
                if k in models and getattr(args, "broker_socket", None):
                    device = route[k]
                    choice = "owned:"+device
                    role, port = managed_target(device, "answer" if k in LLM else k)
                    self.owned[k, choice] = (role, port)
                    self.add(k, choice, device, list(meta), "start", True)
        if args.ir_root and args.mode != "demo":
            self.discover(args.ir_root.resolve())
        if args.weights and args.mode != "demo":
            self.discover_ocr(args.weights.resolve())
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

    def discover_ocr(self, root):
        try:
            runtime, targets = version("openvino"), hardware()
        except (ImportError, PackageNotFoundError):
            self.inventory["PP-OCRv5 Runtime"] = "不可用 / Missing runtime"
            return
        for key in ("det", "rec"):
            folder = root / key / "1"
            if (folder.resolve() != folder or not all((folder / f).is_file() and not (folder / f).is_symlink()
                                                      for f in ("model.xml", "model.bin"))):
                self.inventory["PP-OCRv5 Runtime "+key] = "不可用 / Missing IR"
                continue
            for device, target in targets.items():
                ident = f"ppocrv5:{key}:{device}"
                self.native[ident] = (folder, target, key)
                meta = list(self.profile[key])
                meta[4:] = ["OpenVINO Runtime "+runtime,
                            "Intel UHD 770" if device == "UHD770" else "Intel Core i7-13700 CPU"]
                self.add(key, ident, device, meta, "start", True)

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
                    self.native[ident] = (folder, target, "rerank" if roles == ("rerank",) else "embedding")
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
            if ident not in self.native and (k, ident) not in self.owned:
                remote[k] = ident
        if len({route[k] for k in LLM}) != 1:
            raise InputError("规划、检索词与回答必须复用同一个 LLM / Select one shared LLM")
        meta["ttft"] = meta["answer"]
        cfg = freeze(self.config, self.remote, remote, self.args.uhd_port_offset)
        for k, ident in route.items():
            if (k, ident) in self.owned:
                _, port = self.owned[k, ident]
                target, field = (cfg["llm"], "url") if k in LLM else endpoint(cfg, k)
                target[field] = f"http://127.0.0.1:{port}"+urlsplit(target[field]).path
        return cfg, meta
