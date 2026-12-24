"""One isolated model call per sample; never uses workspace data."""
import asyncio
import time

from campus import Trace, stage
from ingest import InputError

QUESTION = "2030-04-08 项目评审会需要准备什么？"
DOCS = ["评审会需要进度表和风险清单。"] + [f"办公用品登记单 {i}" for i in range(9)]
SPECS = dict(doc="8 chunks", query_embedding="1 query", rerank="10 pairs",
             asr="PCM16 · 16 kHz · 2.70 s", det="736×960 · 1 page", rec="320×48 · 1 region",
             plan="1 date prompt", terms="1 search prompt", answer="1 answer prompt")


async def measure(job, api):
    import httpx
    key = job.options["role"]
    job.options.update(spec=SPECS[key], total=3, warm=1, parallel=1)
    if key in ("det", "rec"):
        import numpy as np
        from ocr import infer
        shape = (960, 736, 3) if key == "det" else (48, 320, 3)
        tensor = np.zeros(shape, dtype="float32")
        tensor[::8, 10:240] = 1
    if key == "asr":
        if not getattr(api, "assets", None):
            raise InputError("缺少合成音频 / No fixture")
        audio = (api.assets/"synthetic.wav").read_bytes()
    with httpx.Client(timeout=60, trust_env=False) as client:
        for i in range(4):
            if job.cancel.is_set():
                return
            if i == 1:
                job.start = time.monotonic()
            trace = Trace(job.cancel)
            row = dict(trace=trace, warm=i == 0, finished=False, ok=False)
            job.rows.append(row)
            with stage(trace, "total"), stage(trace, key):
                if key in ("doc", "query_embedding"):
                    texts = DOCS[:8] if key == "doc" else [QUESTION]
                    vectors = await api.embed("doc" if key == "doc" else "query", texts)
                    if len(vectors) != len(texts) or not all(len(v) == 1024 for v in vectors):
                        raise InputError("向量维度错误 / Invalid vectors")
                    trace.counts[key] = len(texts)
                elif key == "rerank":
                    await api.rank(QUESTION, DOCS)
                    trace.counts[key] = len(DOCS)
                elif key == "asr":
                    if not (await api.transcribe_bytes(audio, ".wav")).strip():
                        raise InputError("语音输出为空 / Empty ASR")
                    trace.counts[key] = 1
                elif key in ("det", "rec"):
                    result = await asyncio.to_thread(infer, client, api.config["ocr"][key], tensor)
                    if not result.size:
                        raise InputError("OCR 输出为空 / Empty OCR")
                    trace.counts[key] = 1
                else:
                    instruction = {"plan": "只输出问题中的日期。", "terms": "只输出一个检索词。",
                                   "answer": "根据资料简答并标记[1]。"}[key]
                    await api.chat(instruction, ms=trace, question=QUESTION, evidence={"1": DOCS[0]})
                trace.check()
            row.update(ok=True, finished=True)
