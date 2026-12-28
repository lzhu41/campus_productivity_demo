"""What can be deployed to a platform, and which platform gets what.

One list, read by the deployment (provision.py, update.py) and by the hub's model page.
A platform is "b70" (serves from its own Arc Pro B70) or "igpu" (no large-model card).
"""
import json

import bline
import igpu_llm
from container_broker import LLM, VLLM

SOURCE_ROOT = "/home/intel/lingyun/e2e_demo_for_solution/campus_productivity"  # on P1
SOURCE_IR = "/home/intel/lingyun/corecl/models_genai"
SOURCE_OFFICIAL = "/home/intel/lingyun/official_ocr"
KINDS = ("b70", "igpu")
VLLM_TAG, BLINE_TAG = VLLM.split("@")[0], "bline:ad1405d-neo26.44"


def p1(path, target):
    """A folder that P1 has; `path` is under its application root unless absolute."""
    return dict(kind="dir", source="p1", path=path if path.startswith("/") else f"{SOURCE_ROOT}/{path}", target=target)


def bundle(folder, target):
    """A folder that collect_models.sh put into the bundle on the hub host."""
    return dict(kind="dir", source="bundle", path=f"models/{folder}", target=target)


def image(ref, archive=None):
    """A container image: from P1, or from a saved archive in the bundle."""
    return dict(kind="image", ref=ref, archive=archive)


def item(ident, group, title, engine, precision, devices, size, parts, kinds=KINDS, required=False,
         memory=0, note=""):
    return dict(id=ident, group=group, title=title, engine=engine, precision=precision, devices=devices,
                size=size, parts=parts, kinds=kinds, required=required, memory=memory, note=note)


def extra(name):
    return p1(f"models_extra/{name}", f"models_extra/{name}")


def genai(name):
    return p1(f"{SOURCE_IR}/{name}", f"models_genai/{name}")


def vllm_small(ident, title, precision, folder, size):
    return item(ident, "B70 vLLM", title, "vLLM XPU 0.35.0", precision, "B70", size,
                [p1(f"models/vllm/{folder}", f"models/vllm/{folder}"), image(VLLM_TAG)], kinds=("b70",))


def igpu(ident, role, title, precision, size, archive, memory):
    variant = igpu_llm.VARIANTS[role]
    return item(ident, "核显大模型", title, variant.framework, precision, "核显", size,
                [bundle(variant.folder, f"models/llm/{variant.folder}"), image(variant.image, archive)],
                kinds=("igpu",), memory=memory)


ITEMS = [
    item("base", "基础", "BGE-large-zh 向量、BGE-reranker-large、Whisper large-v3-turbo、PP-OCRv5 mobile",
         "OVMS 2026.5.0", "FP16", "CPU / 核显 / B70", 4, [], required=True, note="每个平台都装"),
    item("ppocrv5_server", "OCR", "PP-OCRv5 server", "OpenVINO / OVMS", "FP16", "CPU / 核显 / B70 / NPU", .1,
         [extra("ppocrv5_server")]),
    item("ppocrv5_int8", "OCR", "PP-OCRv5 mobile、server", "OpenVINO / OVMS", "INT8", "CPU / 核显 / B70 / NPU", .1,
         [extra("ppocrv5_mobile_int8"), extra("ppocrv5_server_int8")]),
    item("ocr_official", "OCR", "官方 PaddleOCR 整条流水线", "PaddleX 3.8.0 + OpenVINO", "FP32",
         "CPU / 核显 / B70", 2.2, [p1(SOURCE_OFFICIAL, "official"), extra("official_ocr")]),
    item("ocr_vl", "OCR", "PaddleOCR-VL 1.8 两条流水线", "OpenVINO（B70 另有 vLLM）", "FP16", "核显 / B70", 5,
         [p1("private/paddleocr-vl", "private/paddleocr-vl"), p1("models/paddleocr-vl", "models/paddleocr-vl")]),
    item("siglip2", "多模态", "SigLIP2", "OpenVINO / OVMS", "FP16", "CPU / 核显 / B70 / NPU", .8, [extra("siglip2")]),
    item("siglip2_int8", "多模态", "SigLIP2", "OpenVINO / OVMS", "INT8", "CPU / 核显 / B70 / NPU", .4,
         [extra("siglip2_int8")]),
    item("qwen3vl_embedding", "多模态", "Qwen3-VL-Embedding-2B", "OpenVINO / OVMS", "INT8",
         "CPU / 核显 / B70 / NPU", .1, [extra("qwen3vl_embedding")]),
    item("qwen3vl_reranker", "多模态", "Qwen3-VL-Reranker-2B", "OpenVINO / OVMS", "INT8",
         "CPU / 核显 / B70 / NPU", .1, [extra("qwen3vl_reranker")]),
    item("whisper_int8", "语音", "Whisper large-v3-turbo", "OpenVINO / OVMS", "INT8", "CPU / 核显 / B70", .1,
         [extra("whisper_int8")]),
    item("tts", "语音", "语音合成（测试音频）", "sherpa-onnx", "—", "CPU", .5, [p1("private/tts", "private/tts")]),
    item("genai_embedding", "GenAI", "BGE-large-zh", "OpenVINO GenAI", "FP16 / INT8", "CPU / 核显 / B70 / NPU", 1,
         [genai("bge-large-zh-v1.5")]),
    item("genai_rerank", "GenAI", "BGE-reranker-large", "OpenVINO GenAI", "FP16 / INT8", "CPU / 核显 / B70 / NPU", 1.8,
         [genai("bge-reranker-large")]),
    item("genai_rerank_base", "GenAI", "BGE-reranker-base", "OpenVINO GenAI / OVMS", "FP16 / INT8",
         "CPU / 核显 / B70", .9, [genai("bge-reranker-base")]),
    item("llm_vllm", "B70 大模型", "Qwen3.6-35B-A3B", "vLLM XPU 0.35.0", "AWQ INT4", "B70", 46,
         [p1(f"models/{LLM}", f"models/{LLM}"), image(VLLM_TAG)], kinds=("b70",), required=True,
         note="B70 平台的回答模型"),
    vllm_small("vllm_embedding", "BGE-large-zh", "FP16", "bge-large-zh-v1.5", .7),
    vllm_small("vllm_rerank", "BGE-reranker-large", "FP16", "bge-reranker-large", 1.1),
    vllm_small("vllm_ocrvl", "PaddleOCR-VL-1.8-0.9B", "BF16", "PaddleOCR-VL-1.8-0.9B", 1.9),
    vllm_small("vllm_vl_embedding", "Qwen3-VL-Embedding-2B", "BF16", "Qwen3-VL-Embedding-2B", 4.3),
    vllm_small("vllm_vl_rerank", "Qwen3-VL-Reranker-2B", "BF16", "Qwen3-VL-Reranker-2B", 4.3),
    item("bline", "B70 大模型", "Qwen4-35B-A3B B-Line", "B-Line (Xenithium)", "INT4", "B70", 47,
         [p1(f"models/{bline.FOLDER}", f"models/{bline.FOLDER}"), image(BLINE_TAG)], kinds=("b70",)),
    item("llm35_igpu", "核显大模型", "Qwen3.6-35B-A3B", "OVMS 2026.5.0", "INT4", "核显", 19,
         [bundle("qwen3.6-35b-igpu", "models/uhd/llm")], kinds=("igpu",), memory=60,
         note="首次部署时选中则作为回答模型"),
    igpu("llm_qwen4", "llm_qwen4", "Qwen4-35B-A3B", "INT4", 39, "ovms-weekly.tar", 60),
    igpu("llm_9b_int4", "llm_9b_int4", "Qwen3.5-9B", "INT4", 6, "ovms-2026.5.1.tar", 30),
    igpu("llm_9b_int8", "llm_9b_int8", "Qwen3.5-9B", "INT8", 9, "ovms-2026.5.1.tar", 30),
]
BY_ID = {entry["id"]: entry for entry in ITEMS}


def defaults(kind):
    return [entry["id"] for entry in ITEMS if kind in entry["kinds"]]


def clean(config):
    """A config as saved by the page: only known ids, only kinds they fit, required ones kept."""
    if not isinstance(config, dict):
        raise ValueError("配置格式不对")
    result = dict(defaults={}, platforms={})
    for section in result:
        rows = config.get(section, {})
        if not isinstance(rows, dict) or len(rows) > 60:
            raise ValueError("配置格式不对")
        for name, ids in rows.items():
            if not isinstance(name, str) or not isinstance(ids, list) or not all(i in BY_ID for i in ids):
                raise ValueError("配置里有未知的模型")
            result[section][name] = [entry["id"] for entry in ITEMS if entry["id"] in ids or entry["required"]]
    return result


def load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return clean(json.load(handle))
    except FileNotFoundError:
        return dict(defaults={}, platforms={})


def selected(config, name, kind):
    """The items a platform should have: its own row, else the default for its kind."""
    ids = config.get("platforms", {}).get(name)
    if ids is None:
        ids = config.get("defaults", {}).get(kind)
    if ids is None:
        ids = defaults(kind)
    return [entry for entry in ITEMS if kind in entry["kinds"] and (entry["required"] or entry["id"] in ids)]
