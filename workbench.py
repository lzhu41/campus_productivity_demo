"""Bounded P1 web jobs. Only server-created workspace/index IDs reach disk."""
import asyncio
import base64
import csv
import io
import json
import re
import math
import secrets
import shutil
import tempfile
import threading
import time
import wave
from argparse import Namespace
from collections import deque
from pathlib import Path

from campus import Trace, ask, load, reason, stage
import sysload
from ingest import InputError, decode_files, ingest
import extra_models
import testdata
from probe import SPECS, measure
import igpu_llm
from site_info import SITE


ONLINE = ("asr", "plan", "calendar", "terms", "query_embedding", "recall", "rerank", "answer", "ttft")
OFFLINE = ("parse", "ocr", "det", "rec", "chunk", "doc", "index", "save")
UNITS = dict(plan="output tokens", calendar="queries", terms="output tokens",
             query_embedding="queries", recall="queries", rerank="pairs", answer="output tokens",
             parse="pages", ocr="pages", det="pages", rec="regions", asr="clips",
             chunk="chunks", doc="chunks", index="vectors", save="chunks", **extra_models.UNITS)


def typed_metrics(key, measured, counts, audio_s=None):
    """Per-request figures that only some model types have."""
    def mean(values):
        return round(sum(values)/len(values), 3) if values else None
    result = dict(mean_ms=mean([t[key] for t in measured]))
    if key in ("plan", "terms", "answer"):
        usage = [(t, t.usage.get(key, {})) for t in measured]
        result.update(
            input_tokens=mean([u["prompt_tokens"] for _, u in usage if "prompt_tokens" in u]),
            output_tokens=mean([u["completion_tokens"] for _, u in usage if "completion_tokens" in u]),
            tpot_ms=mean([(t[key]-t["ttft"])/(u["completion_tokens"]-1) for t, u in usage
                          if "ttft" in t and u.get("completion_tokens", 0) > 1]))
    else:
        result["items"] = counts[0] if counts else None
        if audio_s:  # the length of the clip that was sent
            result["audio_s"] = audio_s
            result["rtf"] = (round(result["mean_ms"]/1000/audio_s, 4)
                             if result["mean_ms"] is not None else None)
    return result


# One line per finished single-model test; the columns of the CSV, in order.
RESULT_FIELDS = ("time", "status", "test", "model", "precision", "engine", "device", "choice", "settings",
                 "parallel", "duration_s", "ok", "failed", "p50_ms", "p95_ms", "rps", "rate", "rate_unit",
                 "ttft_ms", "tpot_ms", "rtf", "warm_ms", "mean_ms", "items", "min_ms", "p90_ms", "p99_ms", "max_ms",
                 "internal_ms", "seconds", "tail_s", "input", "audio_s", "spec", "params", "weight_gb", "role", "id", "problem")


def result_record(job, status):
    """What a probe job measured and on what, taken while its frozen profile is still at hand."""
    view = job.view(export=True)
    summary, options = view["summary"], job.options
    role = options["role"]
    meta = list(job.profile.get(role, []))+["N/A"]*6
    # the service the test went to: the only one a probe leases
    service = next(iter(job.deployment.values()), {})
    settings = dict(service.get("settings") or {})
    if service.get("cpus"):
        settings["cpus"] = len(service["cpus"])
    record = {k: summary.get(k) for k in ("ok", "failed", "rps", "rate", "tpot_ms", "rtf", "warm_ms",
                                          "mean_ms", "items")}
    record.update(time=int(time.time()*1000), id=job.id, status=status, role=role,
                  test=options.get("mode", "quick"), parallel=options.get("parallel", 1),
                  duration_s=options.get("duration_s"), p50_ms=summary.get("p50"), p95_ms=summary.get("p95"),
                  ttft_ms=summary.get("ttft"), rate_unit=summary.get("unit"), model=meta[0], precision=meta[1],
                  engine=meta[4], device=meta[5], choice=job.route.get(role), settings=settings,
                  problem=job.problem or next((r.get("error") for r in job.rows if r.get("error")), None))
    measured = [r for r in view["rows"] if not r["warm"] and r["ok"]]
    times = sorted(r["ms"]["total"] for r in measured if "total" in r["ms"])
    internal = [r["internal_ms"][role] for r in measured if role in r["internal_ms"]]
    rank = lambda p: times[math.ceil(len(times)*p/100)-1] if times else None
    record.update(min_ms=times[0] if times else None, p90_ms=rank(90), p99_ms=rank(99),
                  max_ms=times[-1] if times else None,
                  internal_ms=round(sum(internal)/len(internal), 3) if internal else None,
                  seconds=summary.get("seconds"), tail_s=summary.get("tail_s"), spec=options.get("spec"), input=options.get("input"), audio_s=options.get("audio_s"),
                  params=meta[2], weight_gb=meta[3])
    return record


def load_results(path, limit=None, marks=None):
    """Newest first. A line cut short by a crash is skipped, not fatal; a pinned result is always listed."""
    rows = []
    try:
        lines = path.read_text("utf-8").splitlines() if path else []
    except FileNotFoundError:
        lines = []
    for line in reversed(lines):
        try:
            row = json.loads(line)
            mark = (marks or {}).get(row["id"] if marks else None, {})
        except (ValueError, KeyError, TypeError):
            continue
        if limit and len(rows) >= limit and not mark.get("pinned"):
            continue
        rows.append(dict(row, **mark) if mark else row)
    return rows


def results_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, RESULT_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        row = dict(row, time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row.get("time", 0)/1000)),
                   settings=json.dumps(row.get("settings") or {}, ensure_ascii=False))
        writer.writerow(row)
    return out.getvalue().encode("utf-8-sig")  # the mark lets Excel read the Chinese text


async def llm_report(api, trace, before):
    """What one question sent to the language model and got back, stage by stage."""
    calls = {name: dict(trace.usage.get(name, {}), text=sent["text"], reply=sent["reply"],
                        history=sent.get("history", ""), history_tokens=0)
             for name, sent in trace.sent.items()}
    question = next((sent["question"] for sent in trace.sent.values() if sent["question"]), None)
    cached, tokens = None, None
    if hasattr(api, "prompt_cache"):
        after = await api.prompt_cache()
        total = [c.get("prompt_tokens") for c in calls.values()]
        # the totals are the whole server's: trust the difference only if nothing else was sent meanwhile
        if before and after and None not in total and after["queries"]-before["queries"] == sum(total):
            cached = int(after["hits"]-before["hits"])
        tokens = await api.token_count(question) if question else None
        for call in calls.values():
            if call["history"]:
                call["history_tokens"] = await api.token_count(call["history"])
    return dict(question=question, question_tokens=tokens, cached=cached, calls=calls)


BENCH_PARALLEL, BENCH_TOTAL = 64, 256


def next_thread(previous):
    """The turns a follow-up continues: those of the previous answer and that answer itself."""
    row = (previous.get("rows") or [{}])[0]
    llm = row.get("llm") or {}
    reply = llm.get("calls", {}).get("answer", {}).get("reply")
    if previous.get("kind") != "ask" or not row.get("ok") or not llm.get("question") or not reply:
        raise InputError("上一轮对话不能继续，请点“新对话” / Start a new chat")
    return [*previous.get("options", {}).get("thread", []), [llm["question"], reply]][-10:]


async def fit_history(api, thread):
    """The latest turns that leave room for evidence and answer: at most 6, at most 40% of the context."""
    # evidence numbers belong to the turn that retrieved them, so the model is not shown them again
    turns = [(q, re.sub(r" ?\[\d+\]", "", a)) for q, a in thread[-6:]]
    limit = await api.context_limit() if hasattr(api, "context_limit") else None
    while turns:
        text = "\n".join(part for turn in turns for part in turn)
        tokens = await api.token_count(text) if limit else None
        if tokens <= limit*.4 if tokens is not None else len(text) <= 3000:
            break
        turns.pop(0)
    return turns


def history_group(kind):
    return "online" if kind in ("ask", "bench") else kind


def profile(mode, config, weights=None):
    cpu = SITE["cpu"]+" CPU" if weights else "CPU"

    def model(role, expected, precision, params, pattern, engine, device):
        actual = config.get(role, {}).get("model", "N/A")
        files = list(weights.glob(pattern)) if weights and actual == expected else []
        size = sum(p.stat().st_size for p in files)
        return [actual, precision if size else "N/A", params if size else "N/A",
                round(size/1e9, 9) if size else "N/A", engine if size else "HTTP", device if size else "N/A"]

    def algorithm(name, engine="Python"):
        return [name, "—", "—", "—", engine, cpu]

    rule = algorithm("规则 / Rules")
    demo = mode == "demo"
    llm = model("llm", "Qwen3.6-35B-A3B-AWQ", "AWQ INT4 g32", "35B · A3B (nominal)",
                "Qwen3.6-35B-A3B-AWQ/*.safetensors", "vLLM XPU 0.35.0", "Intel Arc Pro B70")
    if SITE["llm_remote"]:
        llm = [config.get("llm", {}).get("model", "N/A"), "AWQ INT4 g32", "35B · A3B (nominal)", "—",
               "vLLM XPU (远程)", "Core 13700+1xB70 · Intel Arc Pro B70"]
    if SITE["llm_none"]:
        llm = ["未配置", "—", "—", "—", "—", "—"]
    if SITE["llm_variant"]:
        item = igpu_llm.VARIANTS[SITE["llm_variant"]]
        llm = [item.served, item.precision, item.parameters,
               round(igpu_llm.size(weights, SITE["llm_variant"]), 3) if weights else "N/A",
               item.framework, "Intel "+SITE["igpu"]]
    if SITE["llm_local"]:
        files = list(weights.glob("uhd/llm/*.bin")) if weights else []
        llm = [config.get("llm", {}).get("model", "N/A"), "AWQ INT4", "35B · A3B (nominal)",
               round(sum(p.stat().st_size for p in files)/1e9, 3), "OVMS 2026.5.0", "Intel "+SITE["igpu"]]
    ov = "OVMS 2026.5.0"
    result = dict(plan=llm if mode == "external" else rule, calendar=algorithm("JSON 日期过滤 / Date filter"),
                  recall=algorithm("二元组余弦 / Bigram cosine") if demo else algorithm("IndexFlatIP · FP32", "FAISS CPU"),
                  index=algorithm("二元组 / Bigrams") if demo else algorithm("IndexFlatIP · FP32", "FAISS CPU"),
                  save=algorithm("本地写入 / Local write", "JSON" if demo else "FAISS + JSON"),
                  parse=algorithm("UTF-8 · PDF 文本层 / Text layer", "Python + Poppler"),
                  chunk=algorithm("空段切分 / Paragraphs · 400/40"))
    result.update(terms=result["plan"], answer=result["plan"], ttft=result["plan"])
    for key, folder in (("query_embedding", "query"), ("doc", "embedding")):
        result[key] = algorithm("二元组 / Bigrams") if demo else model(
            "query" if key == "query_embedding" else "doc", "bge-large-zh-v1.5", "INT8", "325,522,944",
            f"{folder}/openvino_model.bin", ov, cpu)
    result["rerank"] = algorithm("字符重合 / Overlap") if demo else model(
        "rerank", "bge-reranker-large", "INT8", "559,891,971", "rerank/openvino_model.bin", ov, cpu)
    result["ocr"] = algorithm("图像处理 + det/rec / OCR aggregate", "OpenCV + OVMS")
    for key in ("det", "rec"):
        result[key] = model("ocr", "PP-OCRv5", "FP16 mixed IR", "N/A", f"{key}/1/model.bin", ov, cpu)
        if result[key][3] != "N/A":
            result[key][0] = "PP-OCRv5 mobile " + key
    result["asr"] = model("asr", "whisper-large-v3-turbo", "FP16", "N/A",
                          "whisper/openvino_*coder_model.bin", ov, cpu)
    for key in ("doc", "query_embedding", "rerank"):
        if result[key][3] not in ("—", "N/A"):
            result[key][0] = "BAAI/" + result[key][0]
    return result


def snapshot(trace, keys, finished):
    nodes = {}
    for key in keys:
        duration = trace.get(key)
        usage = trace.usage.get(key, {})
        count = trace.counts.get(key, usage.get("completion_tokens"))
        if key in ("query_embedding", "calendar", "recall") and duration is not None:
            count = 1
        state = "waiting"
        if key == trace.failed:
            state = "failed"
        elif key == trace.running:
            state = "running"
        elif duration is not None:
            state = "done"
        elif finished or key in trace.skipped:
            state = "skipped"
        elif key in trace.timestamps or (key == "ttft" and "answer" in trace.timestamps):
            state = "running"
        rate = round(1000*count/duration, 3) if duration and count is not None and state == "done" else None
        nodes[key] = dict(state=state, ms=duration, count=count, unit=UNITS.get(key),
                          rate=rate, usage=usage, ts=trace.timestamps.get(key))
    return nodes


def validate(data, indexes, limit):
    if not isinstance(data, dict):
        raise InputError("无效任务 / Invalid job")
    kind = data.get("kind")
    if kind == "probe":
        name = data.get("input")
        if name is not None and (data.get("role") not in testdata.ROLES or name not in testdata.names(data["role"])):
            raise InputError("测试输入不存在 / Unknown test input")
        if "mode" in data:
            n = data.get("parallel")
            seconds = data.get("duration_s", 60)
            if type(seconds) is not int or not 1 <= seconds <= 300:
                raise InputError("测试时长须为 1–300 整秒 / Invalid duration")
            if (set(data)-{"duration_s", "input"} != {"kind", "role", "mode", "parallel"} or type(n) is not int
                    or n not in (1, 2, 3, 4) or n > limit or data["mode"] not in ("latency", "throughput")
                    or (data["mode"] == "latency" and n != 1)):
                raise InputError("并发参数无效 / Invalid concurrency")
        elif set(data)-{"input"} != {"kind", "role"}:
            raise InputError("无效测速参数 / Invalid probe options")
        if not isinstance(data.get("role"), str) or data["role"] not in SPECS:
            raise InputError("无效测速节点 / Invalid probe")
        return None
    if kind == "build":
        if len(indexes) >= 4:
            raise InputError("每会话最多 4 个索引 / Index limit")
        if data == {"kind": "build", "sample": True}:
            return {p.name: p.read_bytes() for p in Path("samples/office").glob("*.md")}
        if set(data) != {"kind", "files", "authorized"} or data["authorized"] is not True:
            raise InputError("请确认文件授权 / Authorization required")
        return decode_files(data["files"])
    if kind not in ("ask", "bench") or set(data)-{"wav"} != {"kind", "question", "index", "total", "warm", "parallel"}:
        raise InputError("无效参数 / Invalid fields")
    if not isinstance(data["index"], str) or data["index"] not in indexes:
        raise InputError("索引不可用 / Index unavailable")
    text = data["question"]
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 200:
        raise InputError("问题长度 1–200 / Question length")
    n, w, c = data["total"], data["warm"], data["parallel"]
    if (any(type(x) is not int for x in (n, w, c)) or not 1 <= c <= BENCH_PARALLEL
            or not 1 <= n <= BENCH_TOTAL or w != 0 or (kind == "ask" and (n, w, c) != (1, 0, 1))):
        raise InputError("请求或并发越界 / Request limit")
    if "wav" in data:
        try:
            raw = base64.b64decode(data["wav"], validate=True)
            with wave.open(io.BytesIO(raw)) as stream:
                if stream.getparams()[:3] != (1, 2, 16000) or not 0 < stream.getnframes() <= 480000 or len(raw) > 1000000:
                    raise InputError("需要 16 kHz 单声道 PCM16，最多 30 秒 / Invalid WAV")
        except (wave.Error, EOFError, TypeError, ValueError) as exc:
            raise InputError("需要 16 kHz 单声道 PCM16，最多 30 秒 / Invalid WAV") from exc
        return raw
    return None


class Job:
    def __init__(self, data):
        self.id = secrets.token_hex(10)
        self.kind = data["kind"]
        self.options = {k: data[k] for k in ("index", "parallel", "warm", "total", "sample", "role", "mode", "input") if k in data}
        if self.kind == "probe" and "mode" in data:
            self.options["duration_s"] = data.get("duration_s", 60)
        self.reused = False
        self.phase = "等待 / Waiting"
        self.submitted = time.monotonic()
        self.setup = {}
        self.audio = "wav" in data
        self.profile = {}
        self.deployment = {}
        self.cancel = threading.Event()
        self.rows = []
        self.start = self.end = None
        self.status = "running"
        self.problem = None
        self.created = None
        self.route = {}

    def view(self, export=False):
        offline = self.kind == "build"
        rows = list(self.rows)
        for_metrics = [r for r in rows if not r["warm"] and r["finished"]]
        times = sorted(r["trace"]["total"] for r in for_metrics if r["ok"])
        elapsed = ((self.end or time.monotonic()) - self.start) if self.start else 0
        summary = dict(ok=len(times), failed=len(for_metrics)-len(times),
                       wall_ms=round(((self.end or time.monotonic())-self.submitted)*1000, 3),
                       warmed=sum(r["warm"] and r["finished"] for r in rows),
                       seconds=round(elapsed, 3), rps=round(len(times)/elapsed, 3) if elapsed else None)
        if offline:
            trace = rows[0]["trace"] if rows else {}
            duration = trace.get("total")
            counts = getattr(trace, "counts", {})
            summary = dict(total_ms=duration, **{
                name: round(counts[key]*1000/duration, 3) if duration and times else None
                for name, key in (("pages_s", "parse"), ("chunks_s", "chunk"))})
        else:
            for p in (50, 95):
                summary[f"p{p}"] = times[math.ceil(len(times)*p/100)-1] if times else None
            first_tokens = [r["trace"]["ttft"] for r in for_metrics if r["ok"] and "ttft" in r["trace"]]
            summary.update(concurrency=self.options.get("parallel"), ttft_ms=round(
                sum(first_tokens)/len(first_tokens), 3) if first_tokens else None)
        details = []
        keys = OFFLINE if offline else ONLINE
        if self.kind == "probe":
            key = self.options["role"]
            keys = (key, "ttft") if key in ("plan", "terms", "answer") else (key,)
            measured = [r["trace"] for r in for_metrics if r["ok"]]
            counts = [t.counts.get(key, t.usage.get(key, {}).get("completion_tokens")) for t in measured]
            timed = "mode" in self.options
            duration = elapsed*1000 if timed else sum(t[key] for t in measured)
            summary.update(unit=UNITS[key], rate=round(sum(counts)*1000/duration, 2)
                           if counts and duration and None not in counts else None,
                           inflight=sum(not r["finished"] and not r["warm"] for r in rows),
                           warm_ms=rows[0]["trace"].get("total") if rows and rows[0]["warm"] else None,
                           tail_s=round(max(0, elapsed-self.options["duration_s"]), 3) if timed else None,
                           ttft=round(sum(t["ttft"] for t in measured)/len(measured), 2)
                           if measured and all("ttft" in t for t in measured) else None)
            summary.update(typed_metrics(key, measured, counts, self.options.get("audio_s")))
            if timed and not export:
                rows = [r for r in rows if not r["finished"]] + for_metrics[-5:]
        for row in rows:
            trace = row["trace"]
            details.append(dict(warm=row["warm"], ok=row["ok"], finished=row["finished"],
                                error=row.get("error"), answer=row.get("answer"), llm=row.get("llm"),
                                internal_ms=trace.internal.copy(),
                                ms=trace.copy(), ts=trace.timestamps.copy(), counts=trace.counts.copy(),
                                nodes=snapshot(trace, keys, row["finished"])))
        phase = self.phase
        if self.status == "running" and (self.cancel.is_set() or
                                         ("mode" in self.options and elapsed >= self.options["duration_s"])):
            phase = "等待在途请求 / Draining"
        return dict(id=self.id, kind=self.kind, status=self.status, problem=self.problem, reused=self.reused,
                    phase=phase, profile=self.profile, setup_ms=self.setup.copy(), deployment=self.deployment,
                    options=self.options, created=self.created, rows=details, summary=summary, route=self.route)

    async def execute(self, api, session, text, files):
        if self.kind == "probe":
            return await measure(self, api)
        if self.kind == "build":
            self.start = time.monotonic()
            trace = Trace(self.cancel)
            row = dict(trace=trace, warm=False, finished=False, ok=False)
            self.rows.append(row)
            target = session.root / self.id
            with stage(trace, "total"):
                await ingest(files, target, api, trace)
                trace.check()
                load(target, api)
            self.created = self.id
            session.index_specs[self.id] = tuple(self.profile.get("doc", [])[:2])
            session.indexes[self.id] = f"{'样例' if self.options.get('sample') else '上传'} · {len(session.indexes)+1} · {trace.counts['chunk']} chunks · {api.model}"
            row.update(ok=True, finished=True)
            return
        index = self.options["index"]
        try:
            search = load(session.root / index, api)
        except (ValueError, FileNotFoundError) as exc:
            raise InputError("索引不兼容或不可用 / Incompatible or unavailable index") from exc
        self.phase = "复用索引 / Reuse index"
        self.reused = True
        args = Namespace(text=text, audio=None, wav=files, calendar=Path("samples/office.json"))
        args.history = await fit_history(api, self.options.get("thread", []))

        async def request(warm):
            trace = Trace(self.cancel)
            if not files:
                trace.skipped.add("asr")
            if not getattr(api, "config", {}).get("llm", {}).get("stream") or type(api).__name__ != "External":
                trace.skipped.add("ttft")
            row = dict(trace=trace, warm=warm, finished=False, ok=False)
            self.rows.append(row)
            # read outside the timed stages; only a single question can be told apart in the server's totals
            before = await api.prompt_cache() if self.kind == "ask" and hasattr(api, "prompt_cache") else None
            try:
                with stage(trace, "total"):
                    answer = await ask(args, api, search, trace)
                    trace.check()
                if self.kind == "ask":
                    row["answer"] = answer
                row["ok"] = True
            except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError) as exc:
                row["error"] = reason(exc)
            finally:
                if self.kind == "ask" and getattr(trace, "sent", None):
                    row["llm"] = await llm_report(api, trace, before)
                    row["llm"]["turns"] = len(args.history)
                row["finished"] = True

        pending = iter(range(self.options["total"]))

        async def worker():
            while not self.cancel.is_set() and next(pending, None) is not None:
                await request(False)

        self.start = time.monotonic()
        await asyncio.gather(*(worker() for _ in range(self.options["parallel"])))


class Workspace:
    def __init__(self, root):
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.tmp.name)
        self.used = time.monotonic()
        self.indexes = {}
        self.index_specs = {}
        self.index_pipelines = {}  # of the dataset libraries among the indexes
        self.prepared = {}
        self.warm_times = deque()
        self.busy = False
        self.jobs = []


class Workbench:
    def __init__(self, root, limit):
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.results = None  # file that keeps test results across restarts; set by the server
        self.history = None  # folder that keeps finished tasks across restarts; set by the server
        self.samples = None  # the load sampler's file; set by the server
        self.limit = limit
        self.sessions = {}
        self.lock = threading.RLock()
        self.slot = threading.Lock()
        self.warm_times = deque()

    def keep(self, job, status):
        try:
            line = json.dumps(result_record(job, status), ensure_ascii=False)
            with self.lock, self.results.open("a", encoding="utf-8") as f:
                f.write(line+"\n")
        except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
            print("test result not saved:", type(exc).__name__, exc, flush=True)

    def load_of(self, ident, view=None):
        """The system load during one task, or None."""
        view = view or self.recall(ident)
        if not view or not self.history:
            return None
        return sysload.stored(self.history.parent / "task-load", ident, lambda: sysload.of_task(self.samples, view),
                           {key for key, mark in self.marks().items() if mark.get("pinned")})

    def keep_load(self, ident):
        try:
            self.load_of(ident)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print("task load not saved:", type(exc).__name__, exc, flush=True)

    def marks(self):
        """The names and pins viewers gave to tasks; a test result has its task's id, so shares them."""
        try:
            found = json.loads((self.history.parent / "record-marks.json").read_text(encoding="utf-8"))
            return found if isinstance(found, dict) else {}
        except (OSError, ValueError, AttributeError):
            return {}

    def change_record(self, data):
        """{list: task|test, id} with one of label, pinned or delete."""
        ident, which = data.get("id"), data.get("list")
        change = set(data)-{"list", "id"}
        if (which not in ("task", "test") or not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{20}", ident)
                or len(change) != 1 or not change <= {"label", "pinned", "delete"}):
            raise InputError("无效记录操作 / Invalid record change")
        with self.lock:
            if "delete" in change:
                self.drop_record(which, ident)
                return
            marks = self.marks()
            mark = marks.get(ident, {})
            if "label" in change:
                label = data["label"]
                if not isinstance(label, str) or len(label.strip()) > 60:
                    raise InputError("记录名称限 60 字 / Invalid name")
                mark["label"] = label.strip()
            elif type(data["pinned"]) is not bool:
                raise InputError("无效记录操作 / Invalid record change")
            else:
                mark["pinned"] = data["pinned"]
            marks[ident] = {k: v for k, v in mark.items() if v}
            if not marks[ident]:
                del marks[ident]
            if not self.history:
                raise InputError("本机不保存记录 / Records are not kept here")
            part = self.history.parent / "record-marks.part"
            part.write_text(json.dumps(marks, ensure_ascii=False), encoding="utf-8")
            part.replace(self.history.parent / "record-marks.json")

    def drop_record(self, which, ident):
        if which == "test":
            lines = self.results.read_text("utf-8").splitlines() if self.results and self.results.exists() else []
            def other(line):
                try:
                    return json.loads(line)["id"] != ident
                except (ValueError, KeyError, TypeError):
                    return True  # a line this cannot read is left as it is
            kept = [line for line in lines if other(line)]
            if len(kept) == len(lines):
                raise InputError("记录不存在 / No such record")
            part = self.results.with_suffix(".part")
            part.write_text("".join(line+"\n" for line in kept), "utf-8")
            part.replace(self.results)
            return
        jobs = [(s, j) for s in self.sessions.values() for j in s.jobs if j.id == ident]
        if any(j.status == "running" for _, j in jobs):
            raise InputError("任务还在运行 / Still running")
        saved = self.history / (ident+".json") if self.history else None
        if not jobs and not (saved and saved.exists()):
            raise InputError("记录不存在 / No such record")
        for session, job in jobs:
            session.jobs = [j for j in session.jobs if j is not job]
        if saved:
            saved.unlink(missing_ok=True)

    def remember(self, job, status):
        """One file per finished task, shared by every viewer; the newest 50 of each kind and the pinned are kept."""
        try:
            record = dict(ts=int(time.time()*1000), job=dict(job.view(export=True), status=status))
            text = json.dumps(record, ensure_ascii=False)
            with self.lock:
                self.history.mkdir(mode=0o700, parents=True, exist_ok=True)
                part = self.history / (job.id+".part")
                part.write_text(text, encoding="utf-8")
                part.replace(self.history / (job.id+".json"))
                group = [r for r in self.remembered() if history_group(r["kind"]) == history_group(job.kind)]
                for old in [r for r in group if not r.get("pinned")][50:]:
                    (self.history / (old["id"]+".json")).unlink(missing_ok=True)
        except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
            print("task history not saved:", type(exc).__name__, exc, flush=True)

    def remembered(self):
        """What is on disk, newest first; a file that cannot be read is skipped."""
        found, marks = [], self.marks()
        for path in self.history.glob("*.json") if self.history else ():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                job = record["job"]
                found.append(dict(id=job["id"], kind=job["kind"], status=job["status"], ts=record["ts"],
                                  **marks.get(job["id"], {})))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return sorted(found, key=lambda r: r["ts"], reverse=True)

    def recall(self, ident):
        """The saved view of one task, or None."""
        if not self.history or not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{20}", ident):
            return None
        try:
            return json.loads((self.history / (ident+".json")).read_text(encoding="utf-8"))["job"]
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def session(self, token, create=False):
        with self.lock:
            now = time.monotonic()
            for key, session in list(self.sessions.items()):
                if now-session.used > 7200 and not session.busy:
                    session.tmp.cleanup()
                    del self.sessions[key]
            if token not in self.sessions:
                if not create:
                    raise PermissionError
                if len(self.sessions) >= 64:
                    raise InputError("会话已满 / Workspace limit")
                token = secrets.token_urlsafe(32)
                self.sessions[token] = Workspace(self.root)
            session = self.sessions[token]
            session.used = now
            return token, session

    def start(self, session, data, operation, route, metadata=None, locked=False,
              guard=None, release=None, deployment=None, thread=None):
        if not locked and not self.slot.acquire(blocking=False):
            raise BlockingIOError
        try:
            files = validate(data, session.indexes, self.limit)
            job = Job(data)
            job.route = route.copy()
            job.profile = metadata or {}
            job.deployment = deployment or {}
            if thread:
                job.options["thread"] = thread
            with self.lock:
                session.busy = True
                same = [j.id for j in session.jobs if history_group(j.kind) == history_group(job.kind)]
                excluded = set(same[7:])
                session.jobs = [job, *(j for j in session.jobs if j.id not in excluded)]
            threading.Thread(target=self.run, args=(job, operation, session,
                                                    data.get("question"), files, guard, release), daemon=True).start()
            return job.id
        except (RuntimeError, OSError, TypeError, ValueError, KeyError):
            session.busy = False
            if not locked:
                self.slot.release()
            raise

    def run(self, job, operation, session, text, files, guard, release):
        async def work(api):
            if guard:
                job.phase = "校验服务 / Preflight"
                await guard()
            job.phase = "执行 / Inference"
            await asyncio.wait_for(job.execute(api, session, text, files), 1800 if job.kind == "bench" else 600)
            job.end = job.end or time.monotonic()
            if guard:
                try:
                    await guard()
                except InputError:
                    for row in job.rows:
                        row.pop("answer", None)
                        row.update(ok=False, error="Service changed")
                    raise
        status = "failed"
        try:
            asyncio.run(operation(work))
            status = "done" if all(r["ok"] for r in job.rows) else "failed"
        except InputError as exc:
            job.problem = str(exc)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, ImportError) as exc:
            job.problem = job.phase+" · "+type(exc).__name__
        finally:
            job.end = job.end or time.monotonic()
            if job.kind == "build" and not job.created and (session.root / job.id).exists():
                shutil.rmtree(session.root / job.id, ignore_errors=True)
            for row in job.rows:
                if not row["finished"]:
                    row.update(finished=True, error=job.problem or "Interrupted")
            final = "stopped" if job.cancel.is_set() else status
            if job.kind == "probe" and self.results:
                self.keep(job, final)  # before the status, so a page that sees it done finds the line
            if self.history:
                self.remember(job, final)
                if self.samples:  # after the sampler has written the task's last seconds
                    threading.Timer(3, self.keep_load, (job.id,)).start()
            job.status = final
            if job.kind == "build" and job.created and job.status != "done":
                session.indexes.pop(job.created, None)
                session.index_specs.pop(job.created, None)
                shutil.rmtree(session.root / job.created, ignore_errors=True)
                job.created = None
            session.busy = False
            if release:
                release()
            self.slot.release()
