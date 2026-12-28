import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from campus import Trace, stage
from catalog import Catalog
from ir_worker import rank_pairs
from probe import drive
from web import live_point
from monitor import average, busy_percent, discovered, engine_cycles, low_power, npu_devices, npu_values, shared_gb
from ingest import InputError, decode_files
from routing import freeze
from services import Demo, record_usage
from workbench import Job, Workbench, fit_history, next_thread, profile, snapshot, validate


class DeskTests(unittest.IsolatedAsyncioTestCase):
    def test_live_physical_core_totals(self):
        cores = [dict(kind="P", percent=average([100, 0])), dict(kind="P", percent=100),
                 dict(kind="E", percent=25)]
        raw = dict(source="cpu", P=dict(percent=75), E=dict(percent=25), cores=cores)
        live = live_point(raw)
        self.assertEqual(live["P"], dict(percent=150, capacity=200))
        self.assertEqual(live["E"], dict(percent=25, capacity=100))
        self.assertEqual(raw["P"]["percent"], 75)
        cores[1]["percent"] = None
        self.assertIsNone(live_point(raw)["P"]["percent"])
        raw["cores"] = [dict(kind=k, percent=100) for k in ("P", "E") for _ in range(8)]
        self.assertEqual([live_point(raw)[k]["percent"] for k in ("P", "E")], [800, 800])
        gpu = dict(source="GPU0", percent=92)
        self.assertEqual(live_point(gpu), gpu)

    def test_integrated_memory_counts_each_client_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, client, pdev in (("1/fdinfo/3", 7, "0000:00:02.0"), ("1/fdinfo/4", 7, "0000:00:02.0"),
                                       ("2/fdinfo/3", 8, "0000:00:02.0"), ("3/fdinfo/3", 9, "0000:03:00.0")):
                path = Path(tmp)/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"pos:\t0\ndrm-pdev:\t{pdev}\ndrm-client-id:\t{client}\n"
                                "drm-total-system0:\t1000000 KiB\n"
                                "drm-resident-system0:\t0\ndrm-total-cycles-ccs:\t5000\n")
            self.assertEqual(shared_gb("0000:00:02.0", Path(tmp)), 2.048)
            self.assertIsNone(shared_gb("0000:00:09.0", Path(tmp)))

    def test_npu_busy_share_is_the_counter_over_elapsed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)/"accel0/device"
            device.mkdir(parents=True)
            (device/"npu_busy_time_us").write_text("1000000\n")
            (device/"npu_memory_utilization").write_text("68000000\n")
            self.assertEqual(npu_devices(Path(tmp)), [device])
            first, before = npu_values(device, None, 10.0)
            self.assertEqual(first, dict(percent=None, mhz=None, mb=68.0))
            (device/"npu_busy_time_us").write_text("1500000\n")
            self.assertEqual(npu_values(device, before, 12.0)[0]["percent"], 25.0)
            self.assertEqual(npu_devices(Path(tmp)/"absent"), [])

    def test_core_ultra_low_power_cores_are_those_without_l3(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n in (0, 1):
                (Path(tmp)/f"cpu{n}/cache/index3").mkdir(parents=True)
            groups = [("P", [0]), ("E", [1]), ("E", [2])]
            self.assertEqual([k for k, _ in low_power(groups, Path(tmp))], ["P", "E", "LPE"])
            self.assertEqual(low_power(groups, Path(tmp)/"absent"), groups)

    def test_every_card_is_discovered(self):
        data = dict(device_list=[dict(device_id=n, device_name="Intel(R) Arc(TM) Pro B60 Graphics")
                                 for n in range(8)])
        self.assertEqual(discovered(data), [(n, "Arc Pro B60") for n in range(8)])
        # an older xpu-smi names a B70 by its device id only
        self.assertEqual(discovered(dict(device_list=[dict(device_id=0, device_name="Intel(R) Graphics [0xe223]")])),
                         [(0, "Arc Pro B70")])

    def test_i915_engine_time_is_read_as_busy_over_elapsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"1/fdinfo/3"
            path.parent.mkdir(parents=True)
            path.write_text("drm-pdev:\t0000:00:02.0\ndrm-client-id:\t7\ndrm-engine-render:\t500 ns\n"
                            "drm-engine-capacity-video:\t2\n")
            counts = engine_cycles("0000:00:02.0", Path(tmp))
            self.assertEqual(list(counts), [("7", "render")])
            self.assertEqual(counts["7", "render"][0], 500)

    def test_xe_busy_share_uses_the_busiest_engine(self):
        before = {("1", "ccs"): (0, 1000), ("2", "ccs"): (0, 1000), ("1", "bcs"): (0, 1000)}
        after = {("1", "ccs"): (300, 2000), ("2", "ccs"): (200, 2000), ("1", "bcs"): (100, 2000)}
        self.assertEqual(busy_percent(before, after), 50)
        self.assertIsNone(busy_percent({}, after))

    async def test_deadline_and_drain(self):
        job = Job(dict(kind="probe", role="doc", mode="latency", parallel=1))
        now = [1]
        issued = []

        async def invoke(warm):
            if not warm:
                issued.append(now[0])
            now[0] += 3 if warm else 23

        await drive(job, invoke, lambda: now[0])
        self.assertEqual(issued, [4, 27, 50])
        self.assertEqual(job.end-job.start, 69)
        self.assertEqual(job.options["duration_s"], 60)

    async def test_short_latency_window_and_tail(self):
        job = Job(dict(kind="probe", role="doc", mode="latency", parallel=1, duration_s=2))
        now, calls = [10], []

        async def invoke(warm):
            calls.append(warm)
            now[0] += 1.5

        await drive(job, invoke, lambda: now[0])
        result = job.view(export=True)
        self.assertEqual(calls, [True, False, False])
        self.assertEqual(result["options"]["duration_s"], 2)
        self.assertEqual(result["summary"]["seconds"], 3)
        self.assertEqual(result["summary"]["tail_s"], 1)

    async def test_stop_before_refill(self):
        job = Job(dict(kind="probe", role="doc", mode="throughput", parallel=2))
        issued = []

        async def invoke(warm):
            issued.append(warm)
            if not warm:
                job.cancel.set()

        await drive(job, invoke)
        self.assertEqual(issued, [True, False])

    def test_timed_throughput(self):
        spec = dict(kind="probe", role="doc", mode="throughput", parallel=2)
        validate(spec, {}, 2)
        validate(dict(spec, duration_s=300), {}, 2)
        for patch in (dict(mode="latency"), dict(parallel=3),
                      *(dict(duration_s=s) for s in (0, -1, 301, False, 1.0, "2", None))):
            with self.assertRaises(InputError):
                validate(dict(spec, **patch), {}, 2)
        job = Job(spec)
        job.start, job.end = 10, 71
        for i in range(10):
            t = Trace()
            t.update(total=12000, doc=11900)
            t.counts["doc"] = 8
            job.rows.append(dict(trace=t, ok=i!=1, finished=True, warm=i==0))
        s = job.view()["summary"]
        self.assertEqual((s["ok"], s["failed"], s["rate"], s["tail_s"]), (8, 1, round(64/61, 2), 1))
        self.assertEqual(len(job.view(export=True)["rows"]), 10)
        self.assertEqual(len(job.view()["rows"]), 5)

    def test_rank_pairs(self):
        def rerank(query, texts):
            self.assertEqual(len(texts), 1)
            return [(0, float(texts[0]))]
        self.assertEqual(rank_pairs(rerank, "?", ["1", "3", "2"]), [(1, 3.), (2, 2.), (0, 1.)])

    def test_catalog_selection(self):
        args = Namespace(mode="demo", weights=None, uhd_port_offset=None, ir_root=None, vl_root=None)
        catalog = Catalog(args, {}, profile("demo", {}))
        self.assertEqual(len(catalog.options), 12)
        with self.assertRaises(InputError):
            catalog.select(dict(catalog.baseline, rerank="/other"), self.query)
        with self.assertRaises(InputError):
            validate(dict(kind="probe", role="calendar"), {}, 2)
        with self.assertRaises(InputError):
            validate(dict(kind="probe", role="doc", url="other"), {}, 2)

    def test_implicit_index_and_pipeline_are_rejected(self):
        for kind in ("pipeline", "ask", "bench"):
            with self.assertRaises(InputError):
                validate(dict(self.query, kind=kind), {}, 2)

    def test_hot_samples_only(self):
        job = Job(dict(kind="probe", role="answer"))
        job.setup["answer"] = 5000
        for i, ms in enumerate((700, 100, 200, 300)):
            t = Trace()
            t.update(total=ms, answer=ms, ttft=ms/10)
            t.usage["answer"] = {"completion_tokens": 10}
            job.rows.append(dict(trace=t, ok=True, finished=True, warm=i == 0))
        result = job.view()["summary"]
        self.assertEqual((result["p50"], result["p95"], result["ttft"], result["rate"]), (200, 300, 20, 50))
        self.assertEqual((result["mean_ms"], result["output_tokens"]), (200, 10))
        self.assertAlmostEqual(result["tpot_ms"], 20)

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
        await build.execute(Demo(), self.ws, None, validate(spec, {}, 2))
        self.assertEqual(build.view()["rows"][0]["nodes"]["ocr"]["state"], "skipped")
        self.query["index"] = build.created
        job = Job(self.query)
        await job.execute(Demo(), self.ws, self.query["question"], None)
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
        for patch in (dict(parallel=65), dict(parallel=0), dict(warm=-1), dict(total=257), dict(wav="invalid")):
            with self.assertRaises(InputError):
                validate(dict(self.query, kind="bench", **patch), {}, 2)
        with self.desk.slot, self.assertRaises(BlockingIOError):
            self.desk.start(self.ws, self.query, None, {})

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

    async def test_follow_up_carries_earlier_turns(self):
        row = dict(ok=True, llm=dict(question="上线做什么", calls=dict(answer=dict(reply="冒烟测试 [1]。"))))
        thread = next_thread(dict(kind="ask", rows=[row], options={}))
        self.assertEqual(thread, [["上线做什么", "冒烟测试 [1]。"]])
        self.assertEqual(await fit_history(Demo(), thread), [("上线做什么", "冒烟测试。")])
        self.assertEqual(await fit_history(Demo(), [["问", "答"*4000], ["后", "短"]]), [("后", "短")])
        self.assertEqual(len(await fit_history(Demo(), [["问", "答"]]*9)), 6)
        with self.assertRaises(InputError):
            next_thread(dict(kind="ask", rows=[dict(row, ok=False)], options={}))

    async def test_request_isolation(self):
        class Flaky(Demo):
            calls = 0

            async def plan(self, question):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError
                return await super().plan(question)

        spec = dict(kind="build", sample=True)
        build = Job(spec)
        await build.execute(Demo(), self.ws, None, validate(spec, {}, 2))
        job = Job(dict(self.query, index=build.created, kind="bench", total=2))
        await job.execute(Flaky(), self.ws, self.query["question"], None)
        self.assertEqual(job.view()["summary"]["ok"], 1)
        self.assertEqual(job.view()["summary"]["failed"], 1)
