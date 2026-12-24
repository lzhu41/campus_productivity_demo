"""PP-OCRv5 single-page, horizontal text via OVMS KServe binary HTTP."""
import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import yaml


def infer(client, url, image):
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype="<f4")
    head = json.dumps({
        "inputs": [{"name": "x", "datatype": "FP32", "shape": tensor.shape,
                    "parameters": {"binary_data_size": tensor.nbytes}}],
        "outputs": [{"name": "fetch_name_0", "parameters": {"binary_data": True}}],
    }).encode()
    response = client.post(url, content=head + tensor.tobytes(), headers={
        "Content-Type": "application/octet-stream", "Inference-Header-Content-Length": str(len(head))})
    response.raise_for_status()
    n = int(response.headers["Inference-Header-Content-Length"])
    out = json.loads(response.content[:n])["outputs"][0]
    if out["datatype"] != "FP32":
        raise ValueError("OCR 需要 FP32 输出")
    return np.frombuffer(response.content[n:], dtype="<f4").reshape(out["shape"])


def recognize(path, config):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("图像无法解码")
    chars = yaml.safe_load(Path(config["charset"]).read_text("utf-8"))["PostProcess"]["character_dict"]
    alphabet = ["", *chars, " "]
    frame = cv2.resize(image, (736, 960))
    data = (frame / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    lines = []
    with httpx.Client(timeout=60, trust_env=False) as client:
        prob = infer(client, config["det"], data)[0, 0]
        boxes, _ = cv2.findContours((prob > .3).astype("uint8"), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        for x, y, w, h in sorted(map(cv2.boundingRect, boxes), key=lambda b: (b[1], b[0])):
            if min(w, h) < 3:
                continue
            pad = h // 2
            crop = frame[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
            width = min(320, max(1, round(48 * crop.shape[1] / crop.shape[0])))
            row = np.zeros((48, 320, 3), dtype="float32")
            row[:, :width] = cv2.resize(crop, (width, 48)) / 127.5 - 1
            scores = infer(client, config["rec"], row)[0]
            if scores.shape[-1] != len(alphabet):
                raise ValueError("OCR 字典与模型不匹配")
            ids = scores.argmax(axis=1)
            lines.append("".join(alphabet[i] for j, i in enumerate(ids)
                                 if i and (not j or ids[j-1] != i)))
    return "\n".join(lines).strip()
