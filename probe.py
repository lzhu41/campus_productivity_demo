"""One isolated model call per sample; never uses workspace data."""
import asyncio
import time

import extra_models
import testdata
from campus import Trace, stage
from ingest import InputError

QUESTION = "2030-04-08 项目评审会需要准备什么？"
DOCS = ["评审会需要进度表和风险清单。"] + [f"办公用品登记单 {i}" for i in range(9)]
SPECS = dict(doc="8 chunks", query_embedding="1 query", rerank="10 pairs",
             asr="PCM16 · 16 kHz · 2.70 s", det="736×960 · 1 page", rec="320×48 · 1 region",
             plan="1 date prompt", terms="1 search prompt", answer="1 answer prompt", **extra_models.SPECS)


async def warm_model(api, key, assets, trace, pictures=True):
    if key in extra_models.KINDS:
        await extra_models.invoke(api, key, pictures=pictures)
    elif key in ("doc", "query_embedding"):
        vectors = await api.embed("doc" if key == "doc" else "query", [DOCS[0]])
        if len(vectors) != 1 or len(vectors[0]) != 1024:
            raise InputError("Invalid embedding")
    elif key == "rerank":
        await api.rank(QUESTION, DOCS[:2])
    elif key == "asr":
        if not assets:
            raise InputError("Missing synthetic WAV")
        result = await api.transcribe_bytes((assets/"synthetic.wav").read_bytes(), ".wav")
        if not result.strip():
            raise InputError("Empty transcription")
    elif key in ("det", "rec"):
        import httpx
        import numpy as np
        from ocr import infer
        tensor = np.zeros((960, 736, 3) if key == "det" else (48, 320, 3), dtype="float32")
        tensor[::8, 10:240] = 1
        def request():
            with httpx.Client(timeout=15, trust_env=False) as client:
                cfg = api.config["ocr"]
                return infer(client, cfg[key], tensor, cfg.get(key+"_headers"), trace, key)
        result = await asyncio.to_thread(request)
        if not result.size:
            raise InputError("Empty OCR output")
    else:
        data = await api.post("llm", messages=[dict(role="user", content="Reply with OK.")],
                              max_tokens=8, temperature=0,
                              chat_template_kwargs={"enable_thinking": False})
        if not data["choices"][0]["message"]["content"].strip():
            raise InputError("Empty completion")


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
    deadline = job.start + job.options.get("duration_s", 0)

    async def worker():
        issued = 0
        while not job.cancel.is_set() and (clock() < deadline if timed else issued < 3):
            issued += 1
            await request(False)

    await asyncio.gather(*(worker() for _ in range(job.options["parallel"])))
    job.end = clock()
    job.phase = "停止 / Stopped" if job.cancel.is_set() else "测量结束 / Finished"


def ocr_tensor(key, data):
    """The PNG as the model takes it, prepared the way ocr.recognize does."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InputError("图像无法解码 / Bad image")
    if key == "det":
        frame = cv2.resize(image, (736, 960))
        return ((frame / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("float32")
    width = min(320, max(1, round(48 * image.shape[1] / image.shape[0])))
    row = np.zeros((48, 320, 3), dtype="float32")
    row[:, :width] = cv2.resize(image, (width, 48)) / 127.5 - 1
    return row


async def measure(job, api):
    import httpx
    key = job.options["role"]
    data = testdata.load(key, job.options.get("input"))
    value = data["value"]
    job.options.update(spec=data["spec"], input=data["name"], warm=1)
    if "audio_s" in data:
        job.options["audio_s"] = data["audio_s"]
    if "mode" not in job.options:
        job.options.update(total=3, parallel=1)
    if key in ("det", "rec"):
        from ocr import infer
        tensor = ocr_tensor(key, value)
    with httpx.Client(timeout=60, trust_env=False) as client:
        async def invoke(trace):
            with stage(trace, "total"), stage(trace, key):
                if key in extra_models.KINDS:
                    trace.counts[key] = await extra_models.invoke(api, key, data)
                elif key in ("doc", "query_embedding"):
                    vectors = await api.embed("doc" if key == "doc" else "query", value)
                    if len(vectors) != len(value) or not all(len(v) == 1024 for v in vectors):
                        raise InputError("向量维度错误 / Invalid vectors")
                    trace.counts[key] = len(value)
                elif key == "rerank":
                    await api.rank(*value)
                    trace.counts[key] = len(value[1])
                elif key == "asr":
                    if not (await api.transcribe_bytes(value, ".wav")).strip():
                        raise InputError("语音输出为空 / Empty ASR")
                    trace.counts[key] = 1
                elif key in ("det", "rec"):
                    cfg = api.config["ocr"]
                    result = await asyncio.to_thread(infer, client, cfg[key], tensor, cfg.get(key+"_headers"),
                                                     trace, key)
                    if not result.size:
                        raise InputError("OCR 输出为空 / Empty OCR")
                    trace.counts[key] = 1
                else:
                    instruction = {"plan": "只输出问题中的日期。", "terms": "只输出一个检索词。",
                                   "answer": "根据资料简答并标记[1]。"}[key]
                    await api.chat(instruction, ms=trace, question=value["question"],
                                   evidence={"1": value["evidence"]})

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
