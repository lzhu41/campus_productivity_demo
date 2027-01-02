import json
import io
import tempfile
import unittest
from argparse import Namespace
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

import campus
import chain
import monitor
import report
from services import Demo, External, Extractive


class CaseOne(unittest.IsolatedAsyncioTestCase):
    async def test_round_trip(self):
        api = Demo()
        args = Namespace(text=None, audio=None, calendar=Path("samples/calendar.json"))
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            await campus.build(Path("samples/docs"), store, api)
            search = campus.load(store, api)
            hits = search(["实验"])
            self.assertEqual(len(hits), 10)
            self.assertEqual(len(await api.rank("实验", [d["text"] for d in hits])), 3)
            with patch("campus.calendar", wraps=campus.calendar) as tool:
                answer = await campus.ask(args, api, search, {})
                tool.assert_called_once()
            for expected in ("护目镜", "14:00", "[日程]", "[1] course/2030-04-08-lab.md#1"):
                self.assertIn(expected, answer)

    async def test_the_schedule_is_cited_only_when_it_was_looked_up(self):
        class Api(Demo):
            def __init__(self, plan, reply):
                super().__init__()
                self.planned, self.reply = plan, reply

            async def plan(self, question, **_):
                return self.planned

            async def answer(self, *args, **_):
                return self.reply

        looked, skipped = dict(tool="calendar", date="2001-01-01"), dict(tool="none")
        with tempfile.TemporaryDirectory() as tmp:
            await campus.build(Path("samples/docs"), Path(tmp), Demo())
            search = campus.load(Path(tmp), Demo())

            def ask(plan, reply, history=None):
                args = Namespace(text="实验", audio=None, calendar=Path("samples/calendar.json"), history=history)
                return campus.ask(args, Api(plan, reply), search, {})
            # looked up and found nothing is still looked up
            self.assertEqual(await ask(looked, "这天没有安排 [日程]"), "这天没有安排 [日程]")
            with self.assertRaises(ValueError):
                await ask(skipped, "这天没有安排 [日程]")
            self.assertIn("没有查询日程", await ask(skipped, "戴护目镜 [1][日程]"))
            before = [dict(role="user", content="问"), dict(role="assistant", content="答")]
            follow = await ask(skipped, "没有安排 [日程]", before)
            for words in ("没有引用本次检索到的资料", "没有查询日程"):
                self.assertIn(words, follow)
            self.assertEqual(await ask(looked, "没有安排 [日程]", before), "没有安排 [日程]")

    async def test_a_warm_up_runs_through_on_a_library_that_says_nothing_on_its_question(self):
        class Api(Demo):
            async def answer(self, *args, **_):
                return "资料中没有相关内容，证据不足。[9]"

        with tempfile.TemporaryDirectory() as tmp:
            await campus.build(Path("samples/docs"), Path(tmp), Demo())
            trial = await chain.exercise(Api(), Path(tmp).parent, "ask", "text", Path(tmp).name)
            self.assertIn("answer", trial["ms"])
            # a question of the user's is still held to its citations, and the page is told why
            args = Namespace(text="实验", audio=None, calendar=Path("samples/calendar.json"))
            with self.assertRaises(ValueError) as refused:
                await campus.ask(args, Api(), campus.load(Path(tmp), Demo()), {})
            self.assertEqual(campus.reason(refused.exception), "ValueError: 回答缺少有效引用")
        self.assertEqual(campus.reason(KeyError("choices")), "KeyError: 'choices'")
        self.assertNotIn("private", campus.reason(FileNotFoundError(2, "No such file", "/private/x")))

    def test_reject_write_before_read(self):
        with self.assertRaises(ValueError):
            campus.calendar(Path("missing"), {"tool": "write", "date": "2030-04-08"})

    def test_no_calendar_needed(self):
        self.assertEqual(campus.calendar(Path("missing"), {"tool": "none"}), [])
        with self.assertRaises(ValueError):
            campus.calendar(Path("missing"), {"tool": "none", "date": "2030-04-08"})

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2030-04-08.TXT").write_text("甲" * 401, "utf-8-sig")
            first, second = campus.chunks(root)
            self.assertEqual((len(first["text"]), len(second["text"])), (400, 41))
            self.assertEqual(first["date"], "2030-04-08")

    async def test_flat_office(self):
        docs = list(campus.chunks(Path("samples/office")))
        self.assertEqual((docs[0]["category"], docs[0]["date"]), ("meeting", "2030-04-08"))
        api = Extractive({"doc": {"model": "bge"}, "query": {"model": "bge"}}, None)
        plan = await api.plan("2030-04-08 评审准备")
        events = campus.calendar(Path("samples/office.json"), plan)
        result = await api.answer("", events, {"1": docs[0]["text"]}, {})
        self.assertIn("10:00", result)
        self.assertIn("风险清单", result)
        self.assertNotIn("实验课", result)

    async def test_stream(self):
        class Response:
            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                for delta in ({"role": "assistant"}, {"content": ""}, {"content": "资料"}, {"content": "[1]"}):
                    yield "data: " + json.dumps({"choices": [{"delta": delta}]})
                yield "data: [DONE]"

        @asynccontextmanager
        async def stream(method, url, headers, json):
            self.assertTrue(json["stream"])
            yield Response()

        cfg = {"doc": {"model": "bge"}, "query": {"model": "bge"},
               "llm": {"url": "", "model": "test", "stream": True}}
        api = External(cfg, Namespace(stream=stream))
        ms = {}
        self.assertEqual(await api.answer("?", [], {"1": "资料"}, ms), "资料[1]")
        self.assertGreaterEqual(ms["ttft"], 0)

    async def test_failure_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(store=Path(tmp), mode="demo", action="ask", concurrency=2, requests=2)
            base = args.store / args.mode
            await campus.build(Path("samples/office"), base, Demo())
            replies = AsyncMock(side_effect=[ValueError("sensitive"), "success"])
            with patch("campus.ask", replies), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                await campus.run(args, Demo())
            rows = [json.loads(s) for s in (base / "timings.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["ok"] for r in rows), [False, True])
            self.assertNotIn("sensitive", str(rows))
            html = (base / "timeline.html").read_text("utf-8")
            self.assertIn("1/2 OK", html)
            self.assertNotIn("sensitive", html)

    async def test_invalid_rerank_position(self):
        cfg = {"doc": {"model": "bge"}, "query": {"model": "bge"}}
        api = External(cfg, None)
        api.post = AsyncMock(return_value={"results": [{"index": -1}]})
        with self.assertRaises(ValueError):
            await api.rank("评审", ["材料"])

    def test_sampling_and_missing_counters(self):
        self.assertEqual(monitor.cpus("0-2,5"), {0, 1, 2, 5})
        siblings = [monitor.load_percent((0, 0), (20, idle)) for idle in (0, 20)]
        self.assertEqual(monitor.average(siblings), 50)
        self.assertIsNone(monitor.load_percent((3, 0), (3, 0)))
        sample = monitor.gpu_values({"memory": {"read_kbps": {"tile_0": {"current": 1000000}}}})
        self.assertEqual(sample["read"], 1)
        self.assertIsNone(sample["rx"])
        self.assertEqual(report.pct(11, 10), "+10.0%")

    def test_trace_and_report(self):
        trace = campus.Trace()
        with campus.stage(trace, "answer"):
            pass
        self.assertGreater(trace.timestamps["answer"], 0)
        self.assertEqual(report.pair({}, "ttft"), "N/A")
        html = report.timeline({"start": 100, "end": 200, "requests": []},
                               [{"source": "cpu", "ts": 150, "interval_ms": 200,
                                 "P": {"percent": 31}, "ram_gb": 5}])
        self.assertIn("+50ms · 31", html)
        self.assertIn("PCIe RX", html)
