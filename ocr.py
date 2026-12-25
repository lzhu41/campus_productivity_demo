"""PP-OCRv5 single-page, horizontal text via OVMS KServe binary HTTP."""
import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import httpx
import numpy as np
import yaml


def infer(client, url, image, headers=None, trace=None, key=None):
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype="<f4")
    head = json.dumps({
        "inputs": [{"name": "x", "datatype": "FP32", "shape": tensor.shape,
                    "parameters": {"binary_data_size": tensor.nbytes}}],
        "outputs": [{"name": "fetch_name_0", "parameters": {"binary_data": True}}],
    }).encode()
    response = client.post(url, content=head + tensor.tobytes(), headers={
        **(headers or {}), "Content-Type": "application/octet-stream",
        "Inference-Header-Content-Length": str(len(head))})
    response.raise_for_status()
    if headers and trace is not None and "X-Inference-Ms" in response.headers:
        trace.internal[key] = round(trace.internal.get(key, 0) + float(response.headers["X-Inference-Ms"]), 3)
    n = int(response.headers["Inference-Header-Content-Length"])
    out = json.loads(response.content[:n])["outputs"][0]
    if out["datatype"] != "FP32":
        raise ValueError("OCR 需要 FP32 输出")
    return np.frombuffer(response.content[n:], dtype="<f4").reshape(out["shape"])


@lru_cache(maxsize=4)
def characters(path, mtime_ns):
    """Parsing the dictionary takes a quarter of a second; do it once, not for every page."""
    return yaml.safe_load(Path(path).read_text("utf-8"))["PostProcess"]["character_dict"]


def recognize(path, config, trace=None):
    try:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("图像无效或超过限制") from exc
    if image is None:
        raise ValueError("图像无法解码")
    chars = characters(config["charset"], Path(config["charset"]).stat().st_mtime_ns)
    alphabet = ["", *chars, " "]
    frame = cv2.resize(image, (736, 960))
    data = (frame / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    lines = []
    def timed(client, name, arr):
        if trace is not None:
            trace.check()
            trace.timestamps.setdefault(name, time.time_ns()/1e6)
            trace.running = name
        start = time.perf_counter()
        done = False
        try:
            out = infer(client, config[name], arr, config.get(name+"_headers"), trace, name)
            done = True
            return out
        finally:
            if trace is not None:
                trace[name] = round(trace.get(name, 0)+(time.perf_counter()-start)*1000, 3)
                trace.running = None
                if done:
                    trace.counts[name] = trace.counts.get(name, 0)+1
                else:
                    trace.failed = name

    with httpx.Client(timeout=60, trust_env=False) as client:
        prob = timed(client, "det", data)[0, 0]
        boxes, _ = cv2.findContours((prob > .3).astype("uint8"), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if len(boxes) > 160:
            raise ValueError("文字区域过多")
        for x, y, w, h in sorted(map(cv2.boundingRect, boxes), key=lambda b: (b[1], b[0])):
            if min(w, h) < 3:
                continue
            pad = h // 2
            crop = frame[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
            width = min(320, max(1, round(48 * crop.shape[1] / crop.shape[0])))
            row = np.zeros((48, 320, 3), dtype="float32")
            row[:, :width] = cv2.resize(crop, (width, 48)) / 127.5 - 1
            scores = timed(client, "rec", row)[0]
            if scores.shape[-1] != len(alphabet):
                raise ValueError("OCR 字典与模型不匹配")
            ids = scores.argmax(axis=1)
            lines.append("".join(alphabet[i] for j, i in enumerate(ids)
                                 if i and (not j or ids[j-1] != i)))
    return "\n".join(lines).strip()
