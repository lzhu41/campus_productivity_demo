"""INT8 (and otherwise missing) models served by their own OVMS containers.

A machine offers a variant only when its folder exists under <weights>/ovms, which
`python ovms_extra.py --weights ... --extra-root ... --ir-root ...` prepares.
"""
import argparse
import asyncio
import base64
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import extra_models
import std_ocr


BASE = 39401
OFFSET = dict(CPU=0, UHD770=100, B70=200)


@dataclass(frozen=True)
class Variant:
    key: str       # route role or stand-alone kind
    title: str
    model: str     # name OVMS serves it under
    source: str    # "extra:<path>" or "ir:<path>"
    graph: str = ""  # MediaPipe graph copied from this <weights> folder; empty for a plain IR model
    precision: str = "INT8"


VARIANTS = {
    "ov_whisper": Variant("whisper", "whisper-large-v3-turbo", "whisper-int8", "extra:whisper_int8", "whisper"),
    "ov_rerank_base": Variant("rerank", "BAAI/bge-reranker-base", "bge-reranker-base-int8",
                              "ir:bge-reranker-base/int8", "rerank"),
    **{f"ov_{role}_{size}": Variant(role, f"PP-OCRv5 {size} {role}", f"ppocrv5_{size}_{role}_int8",
                                    f"extra:ppocrv5_{size}_int8/{role}")
       for size in ("mobile", "server") for role in ("det", "rec")},
    "ov_vl_embedding": Variant("vl_embedding", "Qwen3-VL-Embedding-2B", "qwen3vl_embedding_int8",
                               "extra:qwen3vl_embedding/text"),
    "ov_vl_rerank": Variant("vl_rerank", "Qwen3-VL-Reranker-2B", "qwen3vl_reranker_int8",
                            "extra:qwen3vl_reranker/text"),
    # the official PaddleOCR pipeline's models; appended last so that no earlier port moves
    **{kind: Variant(kind, title, kind, f"extra:official_ocr/{std_ocr.MODELS[kind][0]}", precision="FP32")
       for kind, title in (("std_doc_ori", "PP-LCNet_x1_0_doc_ori"), ("std_unwarp", "UVDoc"),
                           ("std_det", "PP-OCRv5 mobile det（官方）"), ("std_line_ori", "PP-LCNet_x1_0_textline_ori"),
                           ("std_rec", "PP-OCRv5 mobile rec（官方）"))},
}


def port(name, device, offset=0):
    return BASE+list(VARIANTS).index(name)+OFFSET[device]+offset


def folder(weights, name, device):
    """Graph models keep one folder per target because the device is written in the graph."""
    root = Path(weights)/"ovms"/name
    return root/("cpu" if device == "CPU" else "gpu") if VARIANTS[name].graph else root


def present(weights, name):
    if VARIANTS[name].graph:
        return all((folder(weights, name, d)/"graph.pbtxt").is_file() for d in OFFSET)
    return (folder(weights, name, "CPU")/"1"/"model.bin").is_file()


def size(weights, name):
    return sum(p.stat().st_size for p in folder(weights, name, "CPU").rglob("*.bin")
               if "token" not in p.name) / 1e9


def url(name, device, offset=0):
    item = VARIANTS[name]
    if not item.graph:
        path = f"/v2/models/{item.model}/infer"
    else:
        path = "/v3/audio/transcriptions" if item.key == "whisper" else "/v3/rerank"
    return f"http://127.0.0.1:{port(name, device, offset)}{path}"


class Client:
    """The same call shape as a native worker, over the OVMS HTTP API."""
    concurrent = True  # the server schedules parallel requests itself

    def __init__(self, client, name, device, tokenizer=None):
        self.client, self.name, self.url, self.tokenizer = client, name, url(name, device), tokenizer

    async def post(self, **body):
        return (await self.client.post(self.url, timeout=120, **body)).raise_for_status().json()

    async def tensor(self, prompt, tail, extra=()):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids + list(extra)
        inputs = [dict(name=key, datatype="INT64", shape=list(value.shape), data=value.ravel().tolist())
                  for key, value in extra_models.fit(ids, tail).items()]
        return (await self.post(json=dict(inputs=inputs)))["outputs"][0]["data"]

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
        if key == "whisper":
            data = await self.post(data=dict(model=model),
                                   files=dict(file=("clip.wav", base64.b64decode(args[0]), "audio/wav")))
            return data["text"]
        if key == "rerank":
            data = await self.post(json=dict(model=model, query=args[0], documents=args[1]))
            return [(row["index"], row["relevance_score"]) for row in data["results"]]
        import numpy as np
        if key in extra_models.STD:
            return await asyncio.to_thread(self.tensor_of, key, args[0])
        if key == "vl_embedding":
            rows = []
            for text in args[0]:
                vector = np.asarray(await self.tensor(extra_models.chat("Represent the user's input.", text),
                                                      6, (extra_models.END,)), dtype="float32")
                rows.append((vector/np.linalg.norm(vector)).tolist())
            return rows
        scores = []
        for i, doc in enumerate(args[1]):
            prompt = extra_models.chat(extra_models.SYSTEM,
                                       f"<Instruct>: {extra_models.INSTRUCT}<Query>:{args[0]}\n<Document>:{doc}")
            logit = float((await self.tensor(prompt, 5))[0])
            scores.append((i, float(1/(1+np.exp(-logit)))))
        return sorted(scores, key=lambda item: -item[1])


def link(source, target):
    """Hard links where possible: containers refuse symlinks and copies waste disk."""
    target.mkdir(parents=True, exist_ok=True)
    for item in Path(source).iterdir():
        if item.is_dir():
            link(item, target/item.name)
        elif not (target/item.name).exists():
            try:
                os.link(item, target/item.name)
            except OSError:
                shutil.copy2(item, target/item.name)


def prepare(weights, extra_root, ir_root):
    roots = dict(extra=Path(extra_root), ir=Path(ir_root))
    for name, item in VARIANTS.items():
        kind, _, relative = item.source.partition(":")
        source = roots[kind]/relative
        if not source.is_dir():
            print("skip", name, "- missing", source)
            continue
        if not item.graph:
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
