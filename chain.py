"""Synthetic end-to-end trials. No uploaded input or new workspace index."""
import asyncio
import tempfile
from argparse import Namespace
from pathlib import Path

from campus import Trace, ask, load, stage
from ingest import InputError, ingest
from probe import QUESTION


def fixtures(mode):
    if mode != "ocr":
        return {p.name: p.read_bytes() for p in Path("samples/office").glob("*.md")}
    import cv2
    import numpy as np
    image = np.full((960, 736, 3), 255, dtype=np.uint8)
    cv2.putText(image, "CAMPUS 2030", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise InputError("OCR 合成图像失败 / Synthetic image unavailable")
    return {"campus.png": encoded.tobytes()}


async def exercise(api, root, kind, mode, index):
    trace = Trace()
    with stage(trace, "total"):
        if kind == "build":
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                await ingest(fixtures(mode), Path(tmp), api, trace)
                load(Path(tmp), api)
                if mode == "ocr" and not trace.counts.get("rec"):
                    raise InputError("合成页未经过识别 / Recognition did not run")
        else:
            search = load(root / index, api)
            wav = None
            if mode == "audio":
                if not api.assets:
                    raise InputError("缺少合成音频 / No synthetic audio")
                wav = await asyncio.to_thread((api.assets / "synthetic.wav").read_bytes)
            args = Namespace(text=QUESTION, audio=None, wav=wav, calendar=Path("samples/office.json"),
                             synthetic=True)
            await ask(args, api, search, trace)
    return dict(ms=dict(trace), counts=trace.counts, internal_ms=trace.internal)
