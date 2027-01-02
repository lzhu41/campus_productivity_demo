import argparse
import asyncio
import json
import re
import sys
import time
import tomllib
import uuid
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from services import Demo, External, Extractive, active_stage
from metrics import report


def chunks(root):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md", ".markdown"} or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("文档超出输入目录")
        source = path.relative_to(root)
        match = re.search(r"\d{4}-\d\d-\d\d", path.stem)
        day = date.fromisoformat(match[0]) if match else date.fromtimestamp(path.stat().st_mtime)
        flat = re.match(r"([^_]+)_\d{4}-\d\d-\d\d_", path.stem)
        category = source.parts[0] if len(source.parts) > 1 else (flat[1] if flat else "default")
        yield from split_text(path.read_text("utf-8-sig"), source.as_posix(), category, str(day))


def split_text(text, source, category, day, size=400, overlap=40):
    number = 0
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        while paragraph:
            number += 1
            yield dict(source=source, category=category, date=day, chunk=number, text=paragraph[:size])
            if len(paragraph) <= size:
                break
            paragraph = paragraph[size-overlap:]


def matrix(rows):
    import numpy as np
    data = np.asarray(rows, dtype="float32")
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("无效向量")
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("无效向量范数")
    return data / norms


async def build(root, store, api):
    return await persist(list(chunks(root)), store, api, Trace())


async def persist(docs, store, api, trace):
    if not docs:
        raise ValueError("没有可索引文本")
    state = {"model": api.model, "docs": docs}
    index = None
    vectors = []
    with stage(trace, "doc"):
        for start in range(0, len(docs), 8):
            trace.check()
            batch = docs[start:start+8]
            vectors.extend(await api.embed("doc", [d["text"] for d in batch]))
            trace.counts["doc"] = len(vectors)
    with stage(trace, "index"):
        if isinstance(api, Demo):
            state["grams"] = vectors
        else:
            import faiss
            data = matrix(vectors)
            index = faiss.IndexFlatIP(data.shape[1])
            index.add(data)
        trace.counts["index"] = len(vectors)
    with stage(trace, "save"):
        store.mkdir(parents=True, exist_ok=True)
        if index is not None:
            state["index"] = uuid.uuid4().hex + ".faiss"
            faiss.write_index(index, str(store / state["index"]))
        tmp = store / "manifest.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False), "utf-8")
        tmp.replace(store / "manifest.json")
        trace.counts["save"] = len(docs)
    return len(docs)


def load(store, api):
    state = json.loads((store / "manifest.json").read_text("utf-8"))
    if state["model"] != api.model:
        raise ValueError("模型已改变，请重建索引")
    docs = state["docs"]
    if isinstance(api, Demo):
        vectors = list(map(set, state["grams"]))

        def search(row):
            keys = set(row)
            scores = [len(keys & v) / (len(v) * len(keys))**0.5 for v in vectors]
            return [docs[i] for i in sorted(range(len(docs)), key=scores.__getitem__, reverse=True)[:10]]
    else:
        import faiss
        index = faiss.read_index(str(store / state["index"]))
        if index.ntotal != len(docs):
            raise ValueError("索引与元数据不一致")

        def search(row):
            query = matrix([row])
            if query.shape[1] != index.d:
                raise ValueError("查询向量维度不匹配")
            _, ids = index.search(query, min(10, len(docs)))
            return [docs[i] for i in ids[0]]
    return search


def calendar(path, plan):
    if isinstance(plan, dict) and plan == {"tool": "none"}:
        return []
    if not isinstance(plan, dict) or set(plan) != {"tool", "date"} or plan["tool"] != "calendar":
        raise ValueError("仅支持一次只读日程查询")
    day = plan["date"]
    if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError("日期格式错误")
    return [e for e in json.loads(path.read_text("utf-8-sig")) if e["date"] == day]


class Trace(dict):
    def __init__(self, stop=None):
        super().__init__()
        self.timestamps = {}
        self.usage = {}
        self.sent = {}  # what each language-model stage was sent and wrote back
        self.internal = {}
        self.counts = {}
        self.failed = None
        self.running = None
        self.skipped = set()
        self.stop = stop

    def check(self):
        if self.stop and self.stop.is_set():
            raise InterruptedError("stopped")


@contextmanager
def stage(metrics, name):
    token = None
    if isinstance(metrics, Trace):
        metrics.check()
        metrics.timestamps[name] = time.time_ns() / 1e6
        token = active_stage.set((metrics, name))
    start = time.perf_counter()
    done = False
    try:
        yield
        done = True
    finally:
        metrics[name] = round((time.perf_counter() - start) * 1000, 3)
        if token is not None:
            active_stage.reset(token)
            if not done and not metrics.failed:
                metrics.failed = name


def reason(exc):
    """An error as the page may show it: its kind and what it says, without the paths of an OSError."""
    said = exc.strerror if isinstance(exc, OSError) and exc.filename else str(exc)
    return type(exc).__name__+(f": {said[:200]}" if said else "")


async def ask(args, api, search, ms):
    question = args.text or "2030-04-08 有什么课，要准备什么？"
    if getattr(args, "wav", None):
        with stage(ms, "asr"):
            question = await api.transcribe_bytes(args.wav, ".wav")
            ms.counts["asr"] = 1
    elif args.audio:
        with stage(ms, "asr"):
            question = await api.transcribe(args.audio)
    if getattr(args, "ocr", None):
        from ocr import recognize
        with stage(ms, "ocr"):
            question = await asyncio.to_thread(recognize, args.ocr, api.config["ocr"])
    if not question.strip():
        raise ValueError("输入为空")
    # earlier turns of the conversation; a single question has none
    history = getattr(args, "history", None) or []
    more = {"history": history} if history else {}
    with stage(ms, "plan"):
        plan = await api.plan(question, **more)
    with stage(ms, "calendar"):
        events = await asyncio.to_thread(calendar, args.calendar, plan)
    with stage(ms, "terms"):
        terms = await api.terms(question, events, **more)
    with stage(ms, "query_embedding"):
        vector, = await api.embed("query", [terms])
    with stage(ms, "recall"):
        hits = await asyncio.to_thread(search, vector)
    with stage(ms, "rerank"):
        if isinstance(ms, Trace):
            ms.counts["rerank"] = len(hits)
        order = await api.rank(terms, [d["text"] for d in hits])
        selected = {str(n): hits[i] for n, i in enumerate(order, 1)}
    with stage(ms, "answer"):
        answer = await api.answer(question, events, {k: v["text"] for k, v in selected.items()}, ms, **more)
        refs = list(dict.fromkeys(re.findall(r"\[(\d+)\]", answer)))
        # the schedule can only be cited when it was looked up, whether or not it held anything
        looked_up = plan.get("tool") == "calendar"
        cited = looked_up and "[日程]" in answer
        if history:
            # a follow-up may only rework what was already said, so it is kept and marked, not thrown away
            refs = [k for k in refs if k in selected]
            if not refs and not cited:
                answer += "\n（这一轮的回答没有引用本次检索到的资料）"
        elif getattr(args, "synthetic", False):
            # a warm-up asks its own question of whatever library is picked, which may well hold
            # nothing on it; an answer that says so cites nothing, and the chain has still run
            refs = [k for k in refs if k in selected]
        elif any(k not in selected for k in refs) or (not refs and not cited):
            raise ValueError("回答缺少有效引用")
        if not looked_up and "[日程]" in answer:
            answer += "\n（这一轮没有查询日程，[日程] 标注没有依据）"
        for key in refs:
            item = selected[key]
            page = f" · p.{item['page']}" if "page" in item else ""
            answer += f"\n[{key}] {item['source']}{page}#{item['chunk']} ({item['date']})"
    return answer


async def run(args, api):
    store = args.store / args.mode
    if args.action == "build":
        ms = {}
        with stage(ms, "build"):
            count = await build(args.docs, store, api)
        print(args.mode, count, "chunks", ms, "ms")
        return
    search = load(store, api)
    records = []
    start = time.perf_counter()
    limit = asyncio.Semaphore(args.concurrency)
    store.mkdir(parents=True, exist_ok=True)
    with (store / "timings.jsonl").open("a", encoding="utf-8") as log:
        async def request():
            async with limit:
                trace = Trace()
                record = dict(id=uuid.uuid4().hex, mode=args.mode, ms=trace, ts=trace.timestamps, ok=False,
                              start_ms=round((time.perf_counter()-start)*1000, 3))
                records.append(record)
                try:
                    with stage(record["ms"], "total"):
                        result = await ask(args, api, search, record["ms"])
                    record["ok"] = True
                    print(result)
                except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError) as exc:
                    record["error"] = type(exc).__name__
                finally:
                    if not record["ok"]:
                        record.setdefault("error", "UnexpectedError")
                    line = json.dumps(record)
                    print(line)
                    print(line, file=log, flush=True)

        results = await asyncio.gather(*(request() for _ in range(args.requests)), return_exceptions=True)
    stats = report(records, time.perf_counter()-start, store / "timeline.html")
    print(json.dumps(stats))
    if stats["failed"] or any(isinstance(r, BaseException) for r in results):
        raise SystemExit(1)
    return stats


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "ask"])
    parser.add_argument("--mode", required=True, choices=["demo", "extract", "external"])
    parser.add_argument("--docs", type=Path, default=Path("samples/docs"))
    parser.add_argument("--store", type=Path, default=Path(".local"))
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--config", type=Path, default=Path("p1.local.toml"))
    parser.add_argument("--uhd", nargs="+", choices=["doc", "query_embedding", "rerank", "asr", "det", "rec"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--uhd-port-offset", type=int, default=100)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", type=Path)
    source.add_argument("--text")
    source.add_argument("--ocr", type=Path)
    args = parser.parse_args()
    if not args.calendar:
        if args.action == "ask" and args.mode != "demo":
            parser.error("真实模式必须显式指定 --calendar，避免混入合成日程")
        args.calendar = Path("samples/calendar.json")
    if min(args.requests, args.concurrency) < 1:
        parser.error("请求数与并发数必须为正")
    if args.mode == "demo":
        if args.audio or args.ocr or args.uhd:
            parser.error("离线演示只支持文本")
        print("DEMO 离线模拟，非模型性能")
        return await run(args, Demo())
    config = tomllib.loads(args.config.read_text("utf-8-sig"))
    if args.uhd:
        from routing import devices, freeze
        choices = devices(args.mode, config, args.weights, args.uhd_port_offset)
        route = {k: "UHD770" if k in args.uhd else v[0] for k, v in choices.items()}
        config = freeze(config, choices, route, args.uhd_port_offset)
        print(json.dumps(route))
    roles = ["doc"] if args.action == "build" else ["query", "rerank"]
    if args.action == "ask":
        if not (args.text or args.audio or args.ocr):
            parser.error("请指定输入")
        if args.mode == "external":
            roles.append("llm")
    if args.audio:
        roles.append("asr")
    if args.ocr and not all(config["ocr"].get(k) for k in ("det", "rec", "charset")):
        parser.error("请指定 OCR 的 det、rec 和 charset")
    for role in roles:
        if not config[role]["url"].strip():
            parser.error(f"缺少 {role} URL")
    import httpx
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        cls = External if args.mode == "external" else Extractive
        if cls is Extractive:
            print("EXTRACT 真实检索 + 规则日期与摘录，不含 LLM")
        await run(args, cls(config, client))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
