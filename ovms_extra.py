"""INT8 (and otherwise missing) models served by their own OVMS containers.

A machine offers a variant only when its folder exists under <weights>/ovms, which
`python ovms_extra.py --weights ... --extra-root ... --ir-root ...` prepares.
"""
import argparse
import asyncio
import base64
import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import extra_models
import qwen_vl
import std_ocr


BASE = 39401
OFFSET = dict(CPU=0, UHD770=100, B70=200, NPU=300)
# a graph model is written for its target, and a model of several graphs names it in its config
TARGET = dict(CPU="cpu", UHD770="gpu", B70="gpu", NPU="npu")


@dataclass(frozen=True)
class Variant:
    key: str       # route role or stand-alone kind
    title: str
    model: str     # name OVMS serves it under
    source: str    # "extra:<path>" or "ir:<path>"
    graph: str = ""  # MediaPipe graph copied from this <weights> folder; empty for a plain IR model
    precision: str = "INT8"
    # a multimodal model: its graphs, all served by one container, in the order OVMS loads them
    graphs: tuple = ()
    devices: tuple = ("CPU", "UHD770", "B70")


def multimodal(kind, model, graphs, devices=("CPU", "UHD770")):
    """The static graphs of a multimodal model as classic models; the words and the picture are
    prepared by extra_models, as for the Runtime. The text graph is named like the model and goes
    last, so that its answering means every graph is loaded."""
    name, title, precision, _ = extra_models.MODELS[kind]
    return Variant(kind, title, model, "extra:"+name, precision=precision, graphs=graphs, devices=devices)


# Not on the NPU: the Qwen3-VL language graphs compile there but fail to run on a Core Ultra NPU.
VARIANTS = {
    "ov_whisper": Variant("asr", "whisper-large-v3-turbo", "whisper-int8", "extra:whisper_int8", "whisper"),
    "ov_rerank_base": Variant("rerank", "BAAI/bge-reranker-base", "bge-reranker-base-int8",
                              "ir:bge-reranker-base/int8", "rerank"),
    **{f"ov_{role}_{size}": Variant(role, f"PP-OCRv5 {size} {role}", f"ppocrv5_{size}_{role}_int8",
                                    f"extra:ppocrv5_{size}_int8/{role}")
       for size in ("mobile", "server") for role in ("det", "rec")},
    "ov_vl_embedding": multimodal("vl_embedding", "qwen3-vl-embedding-2b-int8", ("vision", "image", "text")),
    "ov_vl_rerank": multimodal("vl_rerank", "qwen3-vl-reranker-2b-int8", ("vision", "image", "pair", "text")),
    # the official PaddleOCR pipeline's models; appended last so that no earlier port moves
    **{kind: Variant(kind, title, kind, f"extra:official_ocr/{std_ocr.MODELS[kind][0]}", precision="FP32")
       for kind, title in (("std_doc_ori", "PP-LCNet_x1_0_doc_ori"), ("std_unwarp", "UVDoc"),
                           ("std_det", "PP-OCRv5 mobile det（官方）"), ("std_line_ori", "PP-LCNet_x1_0_textline_ori"),
                           ("std_rec", "PP-OCRv5 mobile rec（官方）"))},
    **{f"ov_{kind}": multimodal(kind, model, ("vision", "text"), ("CPU", "UHD770", "NPU"))
       for kind, model in (("siglip", "siglip2-fp16"), ("siglip_int8", "siglip2-int8"))},
}
ORDER = list(VARIANTS)


def port(name, device, offset=0):
    return BASE+ORDER.index(name)+OFFSET[device]+offset


def folder(weights, name, device):
    """Graph models keep one folder per target because the device is written in the graph."""
    root = Path(weights)/"ovms"/name
    return root/TARGET[device] if VARIANTS[name].graph or VARIANTS[name].graphs else root


def present(weights, name):
    item = VARIANTS[name]
    if item.graph:
        return all((folder(weights, name, d)/"graph.pbtxt").is_file() for d in item.devices)
    if item.graphs:
        return all((folder(weights, name, d)/"config.json").is_file() for d in item.devices)
    return (folder(weights, name, "CPU")/"1"/"model.bin").is_file()


def graph_name(name, graph):
    """What OVMS calls a graph of a multimodal model."""
    return VARIANTS[name].model if graph == "text" else graph


def assets(name):
    """Every file one device of a multimodal model needs: the container reads the graphs, the page
    process the tokenizer and, for the reranker, the token table that pictures are joined with."""
    item = VARIANTS[name]
    files = ["config.json", "tokenizer.json"]
    if item.key == "vl_rerank":
        files.append("embed_tokens_fp16.npy")
    return files+[f"{'image' if g == 'pair' else g}/1/{f}"
                  for g in item.graphs if g != "pair" for f in ("model.xml", "model.bin")]


def missing(weights, name, device):
    """The assets this device's folder lacks; with any, the model is not served at all."""
    root = folder(weights, name, device)
    return [f for f in assets(name) if not (root/f).is_file() or (root/f).is_symlink()]


def lacking(files):
    return "缺少模型文件 / Missing model files: "+", ".join(files)


def size(weights, name):
    return sum(p.stat().st_size for p in folder(weights, name, "CPU").rglob("*.bin")
               if "token" not in p.name) / 1e9


def url(name, device, offset=0):
    item = VARIANTS[name]
    if not item.graph:  # a multimodal model answers for all its graphs under its text graph's name
        path = f"/v2/models/{item.model}/infer"
    else:
        path = "/v3/audio/transcriptions" if item.key == "asr" else "/v3/rerank"
    return f"http://127.0.0.1:{port(name, device, offset)}{path}"


def config(name, device):
    """What OVMS reads to serve a multimodal model's graphs."""
    item, models = VARIANTS[name], []
    for graph in item.graphs:
        entry = dict(name=graph_name(name, graph),
                     base_path="/model/"+("image" if graph == "pair" else graph),
                     target_device="GPU" if TARGET[device] == "gpu" else device, nireq=1)
        if item.key.startswith("vl_") and TARGET[device] == "gpu":
            # with the default hints the iGPU returns wrong vectors and scores (OVMS 2026.5.0)
            entry["plugin_config"] = dict(EXECUTION_MODE_HINT="ACCURACY")
        if graph == "pair":  # the picture graph, made long enough for two pictures
            length = qwen_vl.PAIR_LENGTH
            entry["shape"] = dict(inputs_embeds=f"(1,{length},{qwen_vl.HIDDEN})", position_ids=f"(3,1,{length})",
                                  ds=f"(3,{length},{qwen_vl.HIDDEN})", last_idx="(1)")
        models.append(dict(config=entry))
    return dict(model_config_list=models)


class Graph:
    """One graph served by OVMS, called like a compiled model (KServe binary tensors)."""
    TYPES = dict(f32=("FP32", "<f4"), i64=("INT64", "<i8"))

    def __init__(self, client, base, name, path):
        import openvino as ov
        model = ov.Core().read_model(str(path))
        self.client, self.url = client, f"{base}/v2/models/{name}/infer"
        self.inputs = [(p.get_any_name(), p.element_type.get_type_name()) for p in model.inputs]
        # OVMS calls an unnamed output out_<i>
        self.outputs = [p.get_any_name() if p.get_names() else f"out_{i}" for i, p in enumerate(model.outputs)]

    def __call__(self, data):
        import numpy as np
        values = [data[name] for name, _ in self.inputs] if isinstance(data, dict) else data
        head, body = [], []
        for (name, kind), value in zip(self.inputs, values):
            datatype, dtype = self.TYPES[kind]
            tensor = np.ascontiguousarray(value, dtype=dtype)
            head.append(dict(name=name, datatype=datatype, shape=tensor.shape,
                             parameters=dict(binary_data_size=tensor.nbytes)))
            body.append(tensor.tobytes())
        head = json.dumps(dict(inputs=head, outputs=[dict(name=name, parameters=dict(binary_data=True))
                                                    for name in self.outputs])).encode()
        response = self.client.post(self.url, content=b"".join([head, *body]), headers={
            "Content-Type": "application/octet-stream", "Inference-Header-Content-Length": str(len(head))})
        response.raise_for_status()
        start = int(response.headers["Inference-Header-Content-Length"])
        found = []
        for out in json.loads(response.content[:start])["outputs"]:
            shape = [int(size) for size in out["shape"]]
            array = np.frombuffer(response.content, "<f4", int(np.prod(shape)), start).reshape(shape)
            found.append(array)
            start += array.nbytes
        return found


LOADED = {}  # (weights, variant, device) -> Adapter
LOADING = threading.Lock()
SEEN = {}  # (variant, device) -> the instance last seen online


class Adapter:
    """The page process's side of one served model: tokenizer, token table and connections. It is
    built once, and closed when its container or files are gone and no call is still inside."""

    def __init__(self, weights, name, device, version):
        self.where, self.version = (weights, name, device), version
        self.lock, self.users, self.retired = threading.Lock(), 0, False
        self.client = self.model = None

    def build(self):
        import httpx
        weights, name, device = self.where
        root = folder(weights, name, device)
        client = httpx.Client(timeout=120, trust_env=False)
        base = f"http://127.0.0.1:{port(name, device)}"
        graphs = lambda g: Graph(client, base, graph_name(name, g), root/("image" if g == "pair" else g)/"1"/"model.xml")
        self.client, self.model = client, extra_models.load(str(root), None, VARIANTS[name].key, graphs)

    def close(self):
        if self.client:
            self.client.close()
        self.client = self.model = None


def retire(adapter):
    """With LOADING held."""
    adapter.retired = True
    if not adapter.users:
        adapter.close()


def release(name, device):
    with LOADING:
        for key in [k for k in LOADED if k[1:] == (name, device)]:
            retire(LOADED.pop(key))


def observed(name, device, instance):
    """What a look at the service found: None unless it is online. A stopped or replaced container
    takes its adapter with it."""
    with LOADING:
        changed = instance is None or SEEN.get((name, device), instance) != instance
        SEEN[name, device] = instance
    if changed:
        release(name, device)


def served(weights, name, device):
    """The model as extra_models calls it, answered by the OVMS container."""
    def call(*args):
        lost = missing(weights, name, device)
        if lost:
            release(name, device)
            raise ValueError(lacking(lost))
        root = folder(weights, name, device)
        version = tuple((s.st_ino, s.st_mtime_ns, s.st_size) for s in ((root/f).stat() for f in assets(name)))
        key = (str(weights), name, device)
        with LOADING:
            adapter = LOADED.get(key)
            if adapter is None or adapter.version != version:
                if adapter:
                    retire(adapter)
                adapter = LOADED[key] = Adapter(weights, name, device, version)
            adapter.users += 1
        try:
            with adapter.lock:
                if adapter.model is None:
                    adapter.build()
            return adapter.model(*args)
        finally:
            with LOADING:
                adapter.users -= 1
                if adapter.retired and not adapter.users:
                    adapter.close()
    return call


class Client:
    """The same call shape as a native worker, over the OVMS HTTP API."""
    concurrent = True  # the server schedules parallel requests itself

    def __init__(self, client, name, device, weights=None):
        self.client, self.name, self.url = client, name, url(name, device)
        self.weights, self.device = weights, device

    async def post(self, **body):
        return (await self.client.post(self.url, timeout=120, **body)).raise_for_status().json()

    def tensor_of(self, key, picture):
        """A single-model test: one picture sized for the model, without pre- or post-processing."""
        import cv2
        import httpx
        import numpy as np
        from ocr import infer
        image = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
        _, _, height, width = extra_models.STD[key]
        with httpx.Client(timeout=60, trust_env=False) as client:
            return infer(client, self.url, cv2.resize(image, (width, height)).astype("float32")/255)

    async def infer(self, *args):
        key = VARIANTS[self.name].key
        model = VARIANTS[self.name].model
        if VARIANTS[self.name].graphs:
            return await asyncio.to_thread(lambda: served(self.weights, self.name, self.device)(*args))
        if key == "asr":
            data = await self.post(data=dict(model=model),
                                   files=dict(file=("clip.wav", base64.b64decode(args[0]), "audio/wav")))
            return data["text"]
        if key == "rerank":
            data = await self.post(json=dict(model=model, query=args[0], documents=args[1]))
            return [(row["index"], row["relevance_score"]) for row in data["results"]]
        if key in extra_models.STD:
            return await asyncio.to_thread(self.tensor_of, key, args[0])
        raise ValueError("Not served by OVMS: "+key)


def link(source, target):
    """Hard links where possible: containers refuse symlinks and copies waste disk. A file that
    changed at the source replaces the old one; a running container keeps what it has open."""
    target.mkdir(parents=True, exist_ok=True)
    for item in Path(source).iterdir():
        made = target/item.name
        if item.is_dir():
            link(item, made)
            continue
        if made.exists():
            new, old = item.stat(), made.stat()
            if os.path.samestat(new, old) or (new.st_size, new.st_mtime_ns) == (old.st_size, old.st_mtime_ns):
                continue
        fresh = made.with_name(made.name+".new")
        fresh.unlink(missing_ok=True)
        try:
            os.link(item, fresh)
        except OSError:
            shutil.copy2(item, fresh)
        os.replace(fresh, made)


def prepare(weights, extra_root, ir_root):
    roots = dict(extra=Path(extra_root), ir=Path(ir_root))
    for name, item in VARIANTS.items():
        kind, _, relative = item.source.partition(":")
        source = roots[kind]/relative
        if not source.is_dir():
            print("skip", name, "- missing", source)
            continue
        if item.graphs:
            lost = [f for f in assets(name) if f != "config.json" and not (source/f).is_file()]
            if lost:
                print("skip", name, "- missing", ", ".join(lost), "in", source)
                continue
            for device in item.devices:
                target = folder(weights, name, device)
                link(source, target)
                (target/"config.json").unlink(missing_ok=True)
                (target/"config.json").write_text(json.dumps(config(name, device), indent=2))
        elif not item.graph:
            link(source, folder(weights, name, "CPU"))
        else:
            for device in ("CPU", "UHD770"):
                target = folder(weights, name, device)
                link(source, target)
                graph = Path(weights)/("" if device == "CPU" else "uhd")/item.graph/"graph.pbtxt"
                (target/"graph.pbtxt").unlink(missing_ok=True)  # never write through a hard link
                shutil.copyfile(graph, target/"graph.pbtxt")
        print("ready", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--weights", "--extra-root", "--ir-root"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.weights.resolve(), args.extra_root.resolve(), args.ir_root.resolve())
