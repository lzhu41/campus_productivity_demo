import tempfile
import unittest
from pathlib import Path

from campus import Trace, stage
from ingest import InputError, decode_files
from routing import freeze
from services import Demo, record_usage
from workbench import Job, Workbench, snapshot, validate


class DeskTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.desk = Workbench(Path(tmp.name), 2)
        _, self.ws = self.desk.session(None, True)
        self.addCleanup(self.ws.tmp.cleanup)
        self.query = dict(kind="ask", question="2030-04-08 会议", index="sample", total=1, warm=0, parallel=1)

    async def test_private_build_and_query(self):
        spec = dict(kind="build", sample=True)
        build = Job(spec)
        await build.execute(Demo(), self.ws, None, None, validate(spec, {}, 2))
        self.assertEqual(build.view()["rows"][0]["nodes"]["ocr"]["state"], "skipped")
        self.query["index"] = build.created
        job = Job(self.query)
        await job.execute(Demo(), self.ws, None, self.query["question"], None)
        self.assertIn("p.1#", job.view()["rows"][0]["answer"])
        _, other = self.desk.session(None, True)
        self.addCleanup(other.tmp.cleanup)
        with self.assertRaises(InputError):
            validate(self.query, other.indexes, 2)
        with self.assertRaises(PermissionError):
            self.desk.session("unknown")

    def test_limits(self):
        for name in ("../test.txt", "a.exe", "a/b.md"):
            with self.assertRaises(InputError):
                decode_files([dict(name=name, data="YQ==")])
        for patch in (dict(parallel=4), dict(warm=-1), dict(total=25), dict(wav="invalid")):
            with self.assertRaises(InputError):
                validate(dict(self.query, kind="bench", **patch), {}, 2)
        with self.desk.slot, self.assertRaises(BlockingIOError):
            self.desk.start(self.ws, self.query, None, None, {})

    def test_frozen_route(self):
        config = {"ocr": {"det": "http://127.0.0.1:8100/infer", "rec": "fixed"}}
        choices = {"det": ["CPU", "UHD770"], "rec": ["CPU"]}
        result = freeze(config, choices, dict(det="UHD770", rec="CPU"), 100)
        self.assertIn(":8200/", result["ocr"]["det"])
        self.assertIn(":8100/", config["ocr"]["det"])
        self.assertEqual(result["ocr"]["rec"], "fixed")
        with self.assertRaises(ValueError):
            freeze(config, choices, dict(det="CPU", rec="UHD770"), 100)

    def test_usage_and_stop(self):
        job = Job(self.query)
        trace = Trace(job.cancel)
        with stage(trace, "plan"):
            record_usage({"usage": {"completion_tokens": 6}})
        trace["plan"] = 500
        self.assertEqual(snapshot(trace, ["plan"], False)["plan"]["rate"], 12)
        job.cancel.set()
        with self.assertRaises(InterruptedError):
            trace.check()

    async def test_request_isolation(self):
        class Flaky(Demo):
            calls = 0

            async def plan(self, question):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError
                return await super().plan(question)

        job = Job(dict(self.query, kind="bench", total=2))
        await job.execute(Flaky(), self.ws, lambda _: [dict(text="test", source="test", chunk=1, date="")],
                          self.query["question"], None)
        self.assertEqual(job.view()["summary"]["ok"], 1)
        self.assertEqual(job.view()["summary"]["failed"], 1)
