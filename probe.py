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


async def drive(job, request, clock=time.monotonic):
    job.phase = "预热 / Warm-up"
    if job.cancel.is_set():
        return
    await request(True)
    if job.cancel.is_set():
        return
    timed = "mode" in job.options
    job.phase = "测量 / Measuring"
    job.start = clock()
    deadline = job.start + 60

    async def worker():
        issued = 0
        while not job.cancel.is_set() and (clock() < deadline if timed else issued < 3):
            issued += 1
            await request(False)

    await asyncio.gather(*(worker() for _ in range(job.options["parallel"])))
    job.end = clock()
    job.phase = "停止 / Stopped" if job.cancel.is_set() else "测量结束 / Finished"


async def measure(job, api):
    import httpx
    key = job.options["role"]
    job.options.update(spec=SPECS[key], warm=1)
    if "mode" not in job.options:
        job.options.update(total=3, parallel=1)
    else:
        job.options["duration_s"] = 60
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
        async def invoke(trace):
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

        async def request(warm):
            trace = Trace()
            row = dict(trace=trace, warm=warm, finished=False, ok=False)
            job.rows.append(row)
            try:
                await invoke(trace)
                row["ok"] = True
            except (httpx.HTTPError, ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
                row["error"] = type(exc).__name__
                if warm:
                    raise InputError(f"预热失败 / Warm-up failed: {row['error']}") from exc
            finally:
                row["finished"] = True
            if not row["ok"]:
                await asyncio.sleep(.1)

        await drive(job, request)
