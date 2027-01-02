"""Operator-owned model inventory. Only opaque choices and profiles cross HTTP."""
from importlib.metadata import PackageNotFoundError, version
from copy import deepcopy
from filecmp import cmp
from urllib.parse import urlsplit

import bline
import extra_models
import qwen_vl
import igpu_llm
import npu
import ovms_extra
import std_ocr
import vllm_pooling
import paddle_vl
from ingest import InputError
from site_info import SITE
from routing import ROLES, SHIFT, devices, endpoint, freeze


LLM = ("plan", "terms", "answer")
TOOLS = ("calendar", "index", "recall")
BGE = {"bge-large-zh-v1.5": ("doc", "query_embedding"),
       "bge-reranker-base": ("rerank",), "bge-reranker-large": ("rerank",)}


def interchangeable(root, config):
    """Only the qualified, normalized BGE deployment can combine both roles."""
    if not root or any(config[k].get("model") != "bge-large-zh-v1.5" for k in ("doc", "query")):
        return False
    if not config["query"].get("prefix") or config["doc"].get("prefix"):
        return False
    for key, port in (("doc", 39121), ("query", 39122)):
        if config[key].get("url") != f"http://127.0.0.1:{port}/v3/embeddings":
            return False
    a, b = root/"embedding", root/"query"
    try:
        for folder in (a, b):
            if "normalize_embeddings: true" not in (folder/"graph.pbtxt").read_text():
                return False
        files = {p.relative_to(a) for p in a.rglob("*") if p.suffix in (".xml", ".bin")}
        return ({"openvino_model.bin", "openvino_tokenizer.bin"} <= {p.name for p in files}
                and files == {p.relative_to(b) for p in b.rglob("*") if p.suffix in (".xml", ".bin")}
                and all(cmp(a/p, b/p, shallow=False) for p in files))
    except OSError:
        return False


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


def is_b70(name):
    """Some driver versions report the card only by its PCI id."""
    return "B70" in name or "0xe223" in name


def hardware():
    import openvino as ov
    core = ov.Core()
    targets = {"CPU": "CPU"}
    for device in core.available_devices:
        # "UHD770" is the service key of the integrated GPU, whatever its model.
        if device.startswith("GPU") and "INTEGRATED" in str(core.get_property(device, "DEVICE_TYPE")).upper():
            targets["UHD770"] = device
        elif device == "NPU":
            targets["NPU"] = device
    cards = b70_targets(core)
    if cards:
        targets["B70"] = cards[0]  # card 0, where the broker puts a small model by default
    return targets


def b70_targets(core=None):
    """The OpenVINO devices of the B70 cards in PCI order, the order of the broker and the monitor."""
    if not card_present():
        return []
    if core is None:
        import openvino as ov
        core = ov.Core()
    found = []
    for device in core.available_devices:
        if device.startswith("GPU") and is_b70(str(core.get_property(device, "FULL_DEVICE_NAME"))):
            try:
                pci = core.get_property(device, "DEVICE_PCI_INFO")
                place = (pci.domain, pci.bus, pci.device, pci.function)
            except (RuntimeError, AttributeError, TypeError):
                place = (0, 0, 0, 0)
            found.append((place, int(device.partition(".")[2] or 0), device))
    return [device for *_, device in sorted(found)]


def card_present():
    """Only the machine whose own B70 serves the large model offers it to small models."""
    return not (SITE["llm_local"] or SITE["llm_remote"] or SITE["llm_none"])


def has_card():
    try:
        return "B70" in hardware()
    except (ImportError, RuntimeError):
        return False


def device_label(device):
    return dict(UHD770="Intel "+SITE["igpu"], B70="Intel Arc Pro B70", NPU="Intel AI Boost NPU").get(device, SITE["cpu"]+" CPU")


class Catalog:
    def __init__(self, args, config, profile):
        self.args, self.config, self.profile = args, config, profile
        self.remote = devices(args.mode, config, args.weights, args.uhd_port_offset,
                              args.mode != "demo" and bool(args.uhd_port_offset) and has_card())
        self.options = {k: {} for k in self.remote}
        self.native = {}
        self.extra = {}
        self.ovms = {}  # ident -> (variant, device)
        self.combined = set()
        self.inventory = {}
        try:  # the B70 cards a small model may be placed on; an OCR step on a B70 offers them
            self.cards = b70_targets() if args.mode != "demo" else []
        except (ImportError, RuntimeError):
            self.cards = []
        self.baseline = {k: v[0] for k, v in self.remote.items()}
        for device in ("baseline", *SHIFT):
            route = self.baseline if device == "baseline" else {
                k: device if device in v and k in ROLES else v[0] for k, v in self.remote.items()}
            cfg = freeze(config, self.remote, route, args.uhd_port_offset)
            keys = [k for k, d in route.items() if device == "baseline" or d == device and k in ROLES]
            models = [k for k in keys if k not in TOOLS and args.mode != "demo"
                      and (k not in LLM or args.mode == "external")]
            health = check(cfg, models) if models and args.weights else {}
            for k in keys:
                meta = list(profile[k])
                if route[k] == device and device in SHIFT:
                    meta[-1] = device_label(device)
                down = "start" if getattr(args, "broker_socket", None) else "missing"
                state = "ready" if health.get(k, True) else down
                self.add(k, route[k], route[k], meta, state, k in models)
        if args.weights and args.mode != "demo":
            self.combine_embeddings(args.weights)
        if args.ir_root and args.mode != "demo":
            self.discover(args.ir_root.resolve())
        if args.weights and args.mode != "demo":
            self.discover_ocr(args.weights.resolve())
        extra = getattr(args, "extra_root", None)
        if extra and args.mode != "demo":
            self.discover_ocr(extra.resolve()/"ppocrv5_server", "ppocrv5-server", "PP-OCRv5 server")
            for size in ("mobile", "server"):
                self.discover_ocr(extra.resolve()/f"ppocrv5_{size}_int8", f"ppocrv5-{size}-int8",
                                  f"PP-OCRv5 {size}", "INT8")
            self.discover_extra(extra.resolve())
        if args.weights and args.mode != "demo":
            self.discover_pipelines(args.weights.resolve(), extra.resolve() if extra else None)
        if args.weights and args.mode != "demo" and "B70" in self.remote.get("rerank", ()):
            for kind in vllm_pooling.KINDS:
                if not vllm_pooling.present(args.weights, kind):
                    continue
                folder = args.weights/"vllm"/vllm_pooling.MODELS[kind][0]
                size = sum(p.stat().st_size for p in folder.glob("*") if p.suffix in (".bin", ".safetensors"))
                self.extra["B70/vLLM/"+kind.removeprefix("vllm_")] = dict(key=kind, device="B70", profile=[
                    vllm_pooling.MODELS[kind][0], "BF16" if kind in vllm_pooling.VL else "FP16", "N/A", round(size/1e9, 3), "vLLM XPU 0.35.0",
                    device_label("B70")])
        if args.weights and args.mode != "demo":
            self.discover_ovms(args.weights.resolve())
            self.discover_bline(args.weights.resolve())
            self.discover_igpu_llm(args.weights.resolve())
            self.discover_npu(args.weights.resolve(), args.ir_root.resolve() if args.ir_root else None)
        self.use_variant(SITE.get("llm_variant"))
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

    def use_variant(self, role):
        """A machine with no large-model card may name one of its iGPU models as the answer model."""
        ident = igpu_llm.ident(role) if role else None
        if ident not in self.options.get("answer", {}):
            return
        for key in LLM:
            self.options[key].pop(self.baseline[key], None)
            self.remote[key], self.baseline[key] = [ident], ident
        self.config = dict(self.config, llm=igpu_llm.config(role))

    def combine_embeddings(self, root):
        key = "query_embedding"
        for device in self.remote[key]:
            if device not in self.remote["doc"] or not interchangeable(
                    root/"uhd" if device in SHIFT else root, self.config):
                continue
            self.combined.add(device)
            self.options[key][device] = self.options["doc"][device]

    def add(self, key, ident, device, meta, state, model):
        self.options[key][ident] = dict(device=device, profile=meta, state=state, model=model)
        if model:
            title = f"{meta[0]} · {meta[1]}"
            label = {"ready": "就绪 / Ready", "start": "可启动 / On demand",
                     "missing": "未部署 / Endpoint unavailable"}[state]
            if title not in self.inventory or state == "ready" or self.inventory[title].startswith("未部署"):
                self.inventory[title] = label

    def discover_pipelines(self, weights, extra):
        """Each whole OCR pipeline as one process service, on every device of the machine."""
        try:
            runtime, targets = version("openvino"), hardware()
        except (ImportError, PackageNotFoundError):
            return
        complete = lambda folders: all((f/"1"/"model.bin").is_file() for f in folders)
        official = extra and extra/"official_ocr"
        self.discover_paddle_vl(weights, targets, runtime)
        for device, target in targets.items():
            if device == "NPU":  # the pipelines feed their models pictures of any size
                continue
            own = weights/"uhd" if device != "CPU" and complete([weights/"uhd"/"det", weights/"uhd"/"rec"]) else weights
            found = []
            if official and std_ocr.Pool.python(weights.parent/"official").is_file() \
                    and complete([official/name for name, _ in std_ocr.MODELS.values()]):
                found.append(("ocr_std", official, "官方 PaddleOCR 整条流水线", "FP32", "PaddleX 3.8.0 + "))
            if complete([own/"det", own/"rec"]) and (weights/"inference.yml").is_file():
                found.append(("ocr_own", own, "本项目 OCR 整条流水线", "FP16", ""))
            for kind, folder, name, precision, frame in found:
                ident = f"{kind}:{device}"
                self.native[ident] = (folder, target, kind)
                weight = sum(p.stat().st_size for p in folder.glob("*/1/model.bin") if kind == "ocr_std"
                             or p.parents[1].name in ("det", "rec"))
                profile = [name, precision, "N/A", round(weight/1e9, 3), frame+"OpenVINO Runtime "+runtime,
                           device_label(device)]
                self.extra[ident] = dict(key=kind, device=device, profile=profile)
                self.inventory[f"{name} · {precision}"] = "可启动 / On demand"

    def discover_paddle_vl(self, weights, targets, runtime):
        """PaddleOCR-VL: the official pipeline and zhaohb's OpenVINO pipeline, each on the GPUs."""
        folder = weights/"paddleocr-vl"
        if not paddle_vl.installed(weights):
            return
        ov_model = (folder/paddle_vl.OV_MODEL/"llm_stateful.bin").is_file()
        vllm = vllm_pooling.present(weights, "vllm_ocrvl") and "B70" in self.remote.get("rerank", ())
        layout = (folder/paddle_vl.LAYOUT/"inference.pdiparams").is_file()
        # inference of both pipelines crashes on the UHD 770 of the B70 machines
        uhd = "UHD770" in targets and "B70" not in targets
        services = []
        # the split official pipeline: layout on the CPU, the recogniser a service of its own
        if layout and (vllm or uhd and ov_model):
            services.append(("ocr_vl", "CPU", "CPU", "FP32", "PaddleX 3.8.0"))
        for device, target in targets.items():
            if device == "UHD770" and not uhd:
                continue
            found = []
            if device == "UHD770" and ov_model and layout:
                found.append(("ocr_vl", target, "FP16", "PaddleX 3.8.0 + OpenVINO "+runtime))
                found.append(("ocrvl_ov", target, "FP16", "OpenVINO "+runtime))
            if device in ("B70", "UHD770") and ov_model and (folder/paddle_vl.OV_LAYOUT).is_file() \
                    and (paddle_vl.home(weights)/"ov_repo").is_dir():
                found.append(("ocr_vlov", target, "FP16", "zhaohb OpenVINO "+runtime))
            services += [(kind, device, *rest) for kind, *rest in found]
        for kind, device, where, precision, frame in services:
            ident = f"{kind}:{device}"
            name = "PaddleOCR-VL 1.8 " + dict(ocr_vl="官方流程", ocr_vlov="OpenVINO 优化流程（版面 V3）",
                                              ocrvl_ov="识别模型（OpenVINO）")[kind]
            weights_dir = folder/paddle_vl.OV_MODEL
            if (kind, device) == ("ocr_vl", "CPU"):
                name, weights_dir = "PP-DocLayoutV4 版面分析（VL 官方流程）", folder/paddle_vl.LAYOUT
                weight = sum(p.stat().st_size for p in weights_dir.glob("*.pdiparams"))
            else:
                weight = sum(p.stat().st_size for p in weights_dir.glob("*.bin")) if ov_model else 0
            self.native[ident] = (folder, where, kind)
            self.extra[ident] = dict(key=kind, device=device, profile=[
                name, precision, "N/A", round(weight/1e9, 3), frame, device_label(device)])
            self.inventory[f"{name} · {precision}"] = "可启动 / On demand"

    def discover_extra(self, root):
        try:
            version("tokenizers")
            runtime, genai, targets = version("openvino"), version("openvino-genai"), hardware()
        except (ImportError, PackageNotFoundError):
            self.inventory["Extra models"] = "不可用 / Missing runtime"
            return
        for kind, folder in extra_models.discover(root):
            _, name, precision, _ = extra_models.MODELS[kind]
            # a Qwen3-VL folder without its picture graphs reads words only: not offered as Qwen3-VL
            if kind.startswith("vl_") and not qwen_vl.takes_pictures(folder, kind):
                self.inventory[f"{name} · {precision}"] = "不完整：缺图片部分 / Picture graphs missing"
                continue
            for device, target in targets.items():
                ident = f"{kind}:{device}"
                self.native[ident] = (folder, target, kind)
                profile = [name, precision, "N/A", round(extra_models.size(folder, kind), 3),
                           "OpenVINO GenAI "+genai if kind in extra_models.GENAI else "OpenVINO Runtime "+runtime,
                           device_label(device)]
                self.extra[ident] = dict(key=kind, device=device, profile=profile)
                if kind.startswith("vl_"):
                    self.extra[ident]["pictures"] = True  # words and pictures, on every device
            self.inventory[f"{name} · {precision}"] = "可启动 / On demand"

    def discover_ovms(self, weights):
        """Variants served by their own containers; listed only where prepared."""
        for name, item in ovms_extra.VARIANTS.items():
            if not ovms_extra.present(weights, name):
                continue
            for device in item.devices:
                if device == "B70" and not card_present() or device == "NPU" and "NPU" not in hardware():
                    continue
                ident = f"{name}:{device}"
                if item.key in extra_models.KINDS:
                    meta = [item.title, item.precision, "N/A", 0, "", ""]
                else:
                    meta = list(self.profile[item.key])
                    meta[0:2] = [item.title, item.precision]
                meta[2] = "278,044,931" if name == "ov_rerank_base" else "N/A"
                meta[3:] = [round(ovms_extra.size(weights, name), 3), "OVMS 2026.5.0", device_label(device)]
                self.ovms[ident] = (name, device)
                if item.key in extra_models.KINDS:
                    self.extra[ident] = dict(key=item.key, device=device, profile=meta)
                    if item.key in extra_models.VL_KINDS and not ovms_extra.missing(weights, name, device):
                        self.extra[ident]["pictures"] = True
                else:
                    self.add(item.key, ident, device, meta, "start", True)
            self.inventory[f"{item.title} · {item.precision}"] = "可启动 / On demand"

    def discover_npu(self, weights, ir_root):
        """BGE on the NPU, from the IRs the other services already use (INT8)."""
        try:
            version("tokenizers")
            runtime, targets = version("openvino"), hardware()
        except (ImportError, PackageNotFoundError):
            return
        if "NPU" not in targets:
            return
        found = [("bge-large-zh-v1.5", weights/"embedding", "embedding", ("doc", "query_embedding"), None),
                 ("bge-reranker-large", weights/"rerank", "rerank", ("rerank",), None)]
        if ir_root:
            found.append(("bge-reranker-base", ir_root/"bge-reranker-base"/"int8", "rerank", ("rerank",), "278,044,931"))
        for name, folder, kind, roles, parameters in found:
            files = ("openvino_model.xml", "openvino_model.bin", "tokenizer.json")
            if not all((folder/f).is_file() for f in files):
                continue
            ident = f"{name}:int8:NPU"
            self.native[ident] = (folder, "NPU", kind)
            for key in roles:
                meta = list(self.profile[key])
                meta[0:2] = ["BAAI/"+name, "INT8"]
                if parameters:
                    meta[2] = parameters
                meta[3:] = [round((folder/"openvino_model.bin").stat().st_size/1e9, 3),
                            "OpenVINO Runtime "+runtime, device_label("NPU")]
                self.add(key, ident, "NPU", meta, "start", True)

    def discover_igpu_llm(self, weights):
        found = [role for role in igpu_llm.VARIANTS if igpu_llm.present(weights, role)]
        if not found or "UHD770" not in hardware():
            return
        for role in found:
            item = igpu_llm.VARIANTS[role]
            meta = [item.title, item.precision, item.parameters, round(igpu_llm.size(weights, role), 3),
                    item.framework, device_label("UHD770")]
            for key in LLM:
                self.add(key, igpu_llm.ident(role), "UHD770", list(meta), "start", True)

    def discover_bline(self, weights):
        """A second large model, on machines whose own B70 serves the first one."""
        if not (card_present() and "B70" in self.remote.get("answer", ()) and bline.present(weights)):
            return
        size = sum(p.stat().st_size for p in (weights/bline.FOLDER).glob("*.safetensors"))
        meta = [bline.TITLE, "INT4", "35B · A3B (nominal)", round(size/1e9, 3), "B-Line (Xenithium)",
                device_label("B70")]
        for key in LLM:
            self.add(key, bline.IDENT, "B70", list(meta), "start", True)

    def discover_ocr(self, root, prefix="ppocrv5", label=None, precision="FP16"):
        try:
            runtime, targets = version("openvino"), hardware()
        except (ImportError, PackageNotFoundError):
            self.inventory[(label or "PP-OCRv5")+" Runtime"] = "不可用 / Missing runtime"
            return
        for key in ("det", "rec"):
            folder = root / key / "1"
            if (folder.resolve() != folder or not all((folder / f).is_file() and not (folder / f).is_symlink()
                                                      for f in ("model.xml", "model.bin"))):
                self.inventory[(label or "PP-OCRv5")+" Runtime "+key] = "不可用 / Missing IR"
                continue
            for device, target in targets.items():
                if device == "NPU" and key == "det" and prefix not in npu.DET:
                    continue
                ident = f"{prefix}:{key}:{device}"
                self.native[ident] = (folder, target, key)
                meta = list(self.profile[key])
                if label:
                    meta[:4] = [f"{label} {key}", precision, "N/A", round((folder/"model.bin").stat().st_size/1e9, 3)]
                meta[4:] = ["OpenVINO Runtime "+runtime, device_label(device)]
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
                    if device == "NPU":  # added by discover_npu, with its own loader
                        continue
                    ident = f"{name}:{precision}:{device}"
                    self.native[ident] = (folder, target, "rerank" if roles == ("rerank",) else "embedding")
                    for key in roles:
                        meta = list(self.profile[key])
                        meta[0:2] = ["BAAI/"+name, precision.upper()]
                        if name.endswith("-base"):
                            meta[2] = "278,044,931"
                        meta[3:] = [(folder/"openvino_model.bin").stat().st_size/1e9,
                                    "OpenVINO GenAI "+runtime, device_label(device)]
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
            if ident not in self.native and not igpu_llm.role_of(ident):
                remote[k] = self.options[k][ident]["device"]
        if len({route[k] for k in LLM}) != 1:
            raise InputError("规划、检索词与回答必须复用同一个 LLM / Select one shared LLM")
        meta["ttft"] = meta["answer"]
        cfg = freeze(self.config, self.remote, remote, self.args.uhd_port_offset)
        if route["answer"] == bline.IDENT:
            cfg["llm"] = bline.config(self.args.weights.resolve())
        if igpu_llm.role_of(route["answer"]):
            cfg["llm"] = igpu_llm.config(igpu_llm.role_of(route["answer"]))
        query = route["query_embedding"]
        if query in self.combined:
            # Query and document devices may differ. Never borrow the current doc route.
            target = urlsplit(self.config["doc"]["url"])
            port = target.port + (self.args.uhd_port_offset*SHIFT[query] if query in SHIFT else 0)
            cfg["query"]["url"] = target._replace(netloc=f"127.0.0.1:{port}").geturl()
        return cfg, meta
