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
    """One height x width x channels picture."""
    return run(client, url, image.transpose(2, 0, 1)[None], headers, trace, key)


def run(client, url, batch, headers=None, trace=None, key=None):
    """One batch x channels x height x width tensor."""
    tensor = np.ascontiguousarray(batch, dtype="<f4")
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


def pieces(crop):
    """A line wider than the recogniser's 48 x 320 input, cut at its emptiest columns.

    Squeezing it in instead makes the characters unreadably narrow.
    """
    height, width = crop.shape[:2]
    limit = max(1, int(320 * height / 48))
    if width <= limit:
        return [crop]
    gray = crop.mean(axis=2)
    ink = np.abs(gray - np.median(gray)).sum(axis=0)
    parts, start = [], 0
    while width - start > limit:
        low = start + int(limit * .7)
        cut = low + int(np.argmin(ink[low:start+limit]))
        parts.append(crop[:, start:cut])
        start = max(cut, start+1)
    parts.append(crop[:, start:])
    return parts


def recognize(path, config, trace=None, full=False):
    """full keeps the page's shape for detection, reads lines from the original picture and cuts
    long ones: needed for whole document pages. Without it the short form behind the measured
    single-page path is unchanged."""
    try:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("图像无效或超过限制") from exc
    if image is None:
        raise ValueError("图像无法解码")
    chars = characters(config["charset"], Path(config["charset"]).stat().st_mtime_ns)
    alphabet = ["", *chars, " "]
    scale = 1.0
    if full:
        scale = min(736 / image.shape[1], 960 / image.shape[0])
        small = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))),
                           interpolation=cv2.INTER_AREA)
        frame = np.full((960, 736, 3), 255, np.uint8)
        frame[:small.shape[0], :small.shape[1]] = small
    else:
        frame = cv2.resize(image, (736, 960))
    source = image if full else frame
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
            if config.get("local"):  # the models are in this process, not behind a service
                out = config["local"][name](np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype="float32"))
            else:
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
        if len(boxes) > (600 if full else 160):
            raise ValueError("文字区域过多")
        for x, y, w, h in sorted(map(cv2.boundingRect, boxes), key=lambda b: (b[1], b[0])):
            if min(w, h) < 3:
                continue
            pad = h // 2
            left, top, right, bottom = (round(v / scale) if full else v
                                        for v in (max(0, x-pad), max(0, y-pad), x+w+pad, y+h+pad))
            crop = source[top:bottom, left:right]
            if not crop.size:
                continue
            read = []
            for part in (pieces(crop) if full else [crop]):
                width = min(320, max(1, round(48 * part.shape[1] / part.shape[0])))
                row = np.zeros((48, 320, 3), dtype="float32")
                row[:, :width] = cv2.resize(part, (width, 48)) / 127.5 - 1
                scores = timed(client, "rec", row)[0]
                if scores.shape[-1] != len(alphabet):
                    raise ValueError("OCR 字典与模型不匹配")
                ids = scores.argmax(axis=1)
                read.append("".join(alphabet[i] for j, i in enumerate(ids)
                                    if i and (not j or ids[j-1] != i)))
            lines.append("".join(read))
    return "\n".join(lines).strip()
