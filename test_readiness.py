import base64
import gzip
import json
from email.message import Message
import tempfile
import threading
import time
import unittest
from argparse import Namespace
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from catalog import Catalog
from operator_access import local_request
from readiness import Service, Services
from monitor import container_memory, process_memory, usable_perf
from campus import Trace
from unittest.mock import patch
import testdata
from ingest import InputError
from web import Handler, same_instances, chart_version, page_bytes
from workbench import Job, load_results, results_csv
from workbench import Workbench, profile

try:
    import httpx
except ImportError:
    httpx = None


class PerfTests(unittest.TestCase):
    def test_falls_back_to_a_perf_that_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for version in ("6.8.0-1", "7.0.0-44"):
                (Path(tmp)/"linux-tools"/version).mkdir(parents=True)
                (Path(tmp)/"linux-tools"/version/"perf").write_text("")
            works = lambda cmd, **kw: Namespace(returncode=0 if "7.0.0" in cmd[0] else 2)
            with patch("monitor.subprocess.run", works):
                found = usable_perf("/usr/bin/perf", Path(tmp))
        self.assertEqual(Path(found).parent.name, "7.0.0-44")


@unittest.skipUnless(httpx, "httpx is only needed for real-service modes")
class ObserveTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_matching_service_is_online(self):
        service = Service("CPU/OVMS/embedding", "doc", "CPU",
                          "http://u:p@127.0.0.1:39121/v3/embeddings?key=private#secret",
                          "embedding", ("embedding", "INT8", "-", "-", "OVMS", "CPU"))

        async def fixture(path, response):
            def transport(request):
                if request.url.path == path:
                    return response(request)
                return httpx.Response(200)

            async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
                return await service.observe(client, {39121: "7"})

        ready = await fixture("/v3/models", lambda _: httpx.Response(200, json={"data": [{"id": "embedding"}]}))
        self.assertEqual(ready, ("online", "7"))
        self.assertEqual(await fixture("/v3/models", lambda _: httpx.Response(200, json={"data": []})),
                         ("fault", "7"))
        self.assertEqual(await fixture("/v2/health/ready", lambda _: httpx.Response(503)), ("fault", "7"))
        self.assertEqual(service.public("online")["url"], "http://127.0.0.1:39121/v3/embeddings")

        def late(request):
            raise httpx.ReadTimeout("fixture busy", request=request)

        self.assertEqual(await fixture("/v3/models", late), ("busy", "7"))
        services = Services.__new__(Services)
        services.answered = {}
        self.assertEqual(services.settle("doc", "busy", "7"), "fault", "never answered")
        self.assertEqual(services.settle("doc", "online", "7"), "online")
        self.assertEqual(services.settle("doc", "busy", "7"), "online")
        self.assertEqual(services.settle("doc", "busy", "8"), "fault", "another process on the port")
        self.assertEqual(services.settle("doc", "busy", None), "fault", "first silence, socket unknown")
        self.assertEqual(services.settle("new", "busy", None), "fault", "never answered, socket unknown")
        services.settle("doc", "online", "7")
        self.assertEqual(services.settle("doc", "fault", "7"), "fault")  # e.g. another model answers
        self.assertEqual(services.settle("doc", "busy", "7"), "fault", "what it answered before is void")
        self.assertEqual(services.settle("both", "online", (None, "i")), "online")
        self.assertEqual(services.settle("both", "busy", (None, "i")), "fault")

        def unbound(request):
            raise httpx.ConnectError("fixture socket absent", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(unbound)) as client:
            self.assertEqual(await service.observe(client, {}), ("stopped", None))
        self.assertTrue(same_instances({"doc": ready}, {"doc": "7"}))
        self.assertFalse(same_instances({"doc": ready}, {"doc": "8"}))
        self.assertFalse(same_instances({"doc": ("online", None)}, {"doc": None}))


class MemoryTests(unittest.TestCase):
    def test_container_memory_counts_shared_once_and_video_memory_apart(self):
        with tempfile.TemporaryDirectory() as root:
            proc, sysfs = Path(root)/"proc", Path(root)/"sys"
            (proc/"7"/"fdinfo").mkdir(parents=True)
            (sysfs/"docker").mkdir(parents=True)
            (proc/"7"/"cgroup").write_text("0::/docker\n")
            (proc/"7"/"status").write_text("RssAnon:\t1 kB\n")
            (sysfs/"docker"/"cgroup.procs").write_text("7\n")
            (sysfs/"docker"/"memory.stat").write_text("anon 2000000000\nshmem 500000000\nfile 9\n")
            (sysfs/"docker"/"memory.swap.current").write_text("300000000\n")
            (proc/"7"/"smaps_rollup").write_text("00-ff ---p 0 [rollup]\nPss_File:\t488282 kB\n")
            client = "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t4\ndrm-total-vram0:\t1000000 KiB\n"
            for name in ("1", "2"):  # one client, open twice
                (proc/"7"/"fdinfo"/name).write_text(client)
            self.assertEqual(container_memory(7, proc, sysfs), dict(host_gb=2.794, vram_gb=.954, swap_gb=.279))  # 1 GB = 2**30 bytes
            self.assertIsNone(container_memory(8, proc, sysfs))
        self.assertEqual(process_memory([9], root=Path(root)), dict(host_gb=None, vram_gb=None, swap_gb=None))


class ResultTests(unittest.TestCase):
    def test_finished_probe_is_kept_and_read_back_newest_first(self):
        with tempfile.TemporaryDirectory() as root:
            desk = Workbench(Path(root)/"workspaces", 2)
            desk.results = Path(root)/"probe-results.jsonl"
            for n in (1, 4):
                job = Job(dict(kind="probe", role="rerank", mode="throughput", parallel=n, duration_s=5))
                job.profile = dict(rerank=["BAAI/bge-reranker-base", "INT8", "1", .28, "OVMS", "CPU"])
                job.route = dict(rerank="CPU")
                job.deployment = {"x": dict(settings=dict(mode="auto"), cpus=[])}
                for ms in (30, 10, 20):
                    trace = Trace(job.cancel)
                    trace["total"] = trace["rerank"] = ms
                    job.rows.append(dict(trace=trace, warm=False, finished=True, ok=True))
                desk.keep(job, "done")
            desk.results.write_text(desk.results.read_text("utf-8")+"{cut short", "utf-8")
            rows = load_results(desk.results)
            self.assertEqual([r["parallel"] for r in rows], [4, 1])
            self.assertEqual((rows[0]["model"], rows[0]["test"], rows[0]["status"]),
                             ("BAAI/bge-reranker-base", "throughput", "done"))
            self.assertEqual((rows[0]["min_ms"], rows[0]["p99_ms"], rows[0]["max_ms"]), (10, 30, 30))
            text = results_csv(rows).decode("utf-8-sig").splitlines()
            self.assertEqual(len(text), 3)
            self.assertIn("bge-reranker-base", text[1])
            self.assertEqual(load_results(Path(root)/"absent"), [])


class TestInputTests(unittest.TestCase):
    def test_every_listed_file_loads_and_only_listed_names_are_accepted(self):
        listing = testdata.listing()
        for role, (_, default) in testdata.ROLES.items():
            names = [f["name"] for f in listing[role]["files"]]
            self.assertEqual(names, testdata.names(role), role)
            self.assertIn(default, names, role)
            for name in names:
                self.assertTrue(testdata.load(role, name)["spec"].startswith(name))
        self.assertEqual([f["name"] for f in listing["asr"]["files"]], ["zh_10s.wav", "zh_20s.wav", "zh_30s.wav"])
        for name in ("zh_10s.wav", "zh_20s.wav", "zh_30s.wav"):
            self.assertLess(abs(testdata.load("asr", name)["audio_s"]-int(name[3:5])), 3)
        for bad in ("../README.md", "zh_10s.txt", "nope.wav"):
            with self.assertRaises(InputError):
                testdata.load("asr", bad)


class UploadTests(unittest.TestCase):
    def test_upload_is_validated_listed_and_removable(self):
        clip = testdata.load("asr", "zh_10s.wav")["value"]
        png = testdata.load("rec", "line_zh.png")["value"]
        with tempfile.TemporaryDirectory() as root, patch.object(testdata, "UPLOADS", Path(root)):
            self.assertEqual(testdata.upload("asr", "我的 录音.wav", clip), "我的 录音.wav")
            self.assertIn("我的 录音.wav", testdata.names("whisper"))
            self.assertTrue(testdata.load("asr", "我的 录音.wav")["audio_s"] > 10)
            self.assertEqual(testdata.upload("siglip", "cat.png", png), "cat.json")
            self.assertEqual(testdata.load("siglip", "cat.json")["value"][0], "a blue square with a green circle")
            for role, name, data in (("asr", "zh_10s.wav", clip), ("asr", "../x.wav", clip), ("asr", "x.png", png),
                                     ("asr", "bad.wav", b"RIFFnot audio"), ("rerank", "e.json", b'{"query": "q"}')):
                with self.assertRaises(InputError, msg=name):
                    testdata.upload(role, name, data)
            self.assertFalse((Path(root)/"asr"/"bad.wav").exists())
            with self.assertRaises(InputError):
                testdata.remove("asr", "zh_10s.wav")
            testdata.remove("asr", "我的 录音.wav")
            testdata.remove("siglip", "cat.json")
            self.assertEqual([p for p in Path(root).rglob("*") if p.is_file()], [])


class HttpWorkflowTests(unittest.TestCase):
    def test_operator_origin(self):
        headers = Message()
        headers["Host"] = "127.0.0.1:18837"
        self.assertFalse(local_request(headers, True))
        headers["Origin"] = "http://127.0.0.1:18837"
        headers["X-Campus-UI"] = "1"
        self.assertTrue(local_request(headers, True))
        headers["Sec-Fetch-Site"] = "cross-site"
        self.assertFalse(local_request(headers, True))
        headers.replace_header("Sec-Fetch-Site", "same-origin")
        headers.replace_header("Origin", "http://example.com")
        self.assertFalse(local_request(headers, True))

    def test_prepare_does_not_execute_and_does_not_cross_sessions(self):
        args = Namespace(mode="demo", weights=None, uhd_port_offset=None, ir_root=None, vl_root=None)
        with tempfile.TemporaryDirectory() as root, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            srv.mode, srv.profile = "demo", profile("demo", {})
            srv.catalog = Catalog(args, {}, srv.profile)
            srv.services = Services(srv.catalog)
            srv.desk = Workbench(Path(root), 2)
            srv.health_lock, srv.health = threading.Lock(), None
            srv.chart = {name: Path(name[1:]).read_bytes() for name in ("/chart.js", "/chart.css")}
            worker = threading.Thread(target=srv.serve_forever, daemon=True)
            worker.start()
            opener = build_opener(ProxyHandler({}))

            def call(path, body=None, token="", status=200):
                req = Request(f"http://127.0.0.1:{srv.server_port}/{path}",
                              json.dumps(body or {}).encode(),
                              {"Content-Type": "application/json", "X-Workspace": token, "X-Campus-UI": "1"})
                try:
                    response = opener.open(req, timeout=4)
                except HTTPError as exc:
                    response = exc
                with response:
                    payload = response.read()
                    self.assertEqual(response.status, status, payload)
                    return json.loads(payload)

            def done(id, token):
                for _ in range(100):
                    job = call("poll", {"id": id}, token)["job"]
                    if job["status"] != "running":
                        self.assertEqual(job["status"], "done")
                        return job
                    time.sleep(.02)
                self.fail("job timed out")

            try:
                with opener.open(f"http://127.0.0.1:{srv.server_port}/results", timeout=4) as response:
                    self.assertEqual(json.loads(response.read())["rows"], [])
                with opener.open(f"http://127.0.0.1:{srv.server_port}/results.csv", timeout=4) as response:
                    self.assertIn("campus-results-", response.headers["Content-Disposition"])
                packed = Request(f"http://127.0.0.1:{srv.server_port}/testdata", headers={"Accept-Encoding": "GZip, br"})
                with opener.open(packed, timeout=4) as response:
                    self.assertEqual(response.headers["Content-Encoding"], "gzip")
                    self.assertEqual(response.headers["Vary"], "Accept-Encoding")
                    body = response.read()
                    self.assertEqual(int(response.headers["Content-Length"]), len(body))
                with opener.open(f"http://127.0.0.1:{srv.server_port}/testdata", timeout=4) as response:
                    self.assertIsNone(response.headers["Content-Encoding"])
                    self.assertEqual(response.headers["Vary"], "Accept-Encoding")
                    self.assertEqual(json.loads(response.read()), json.loads(gzip.decompress(body)))
                wav = Request(f"http://127.0.0.1:{srv.server_port}/testdata/asr/zh_10s.wav",
                              headers={"Accept-Encoding": "gzip"})
                with opener.open(wav, timeout=4) as response:
                    self.assertIsNone(response.headers["Content-Encoding"])
                    self.assertIsNone(response.headers["Vary"])
                # the diagram's script: compressed, and kept under the version the page asks for
                for name, mime in (("chart.js", "text/javascript"), ("chart.css", "text/css")):
                    asked = Request(f"http://127.0.0.1:{srv.server_port}/{name}?v={chart_version(srv.chart)}",
                                    headers={"Accept-Encoding": "gzip"})
                    with opener.open(asked, timeout=4) as response:
                        self.assertEqual(response.headers["Content-Type"], mime+"; charset=utf-8")
                        self.assertIn("immutable", response.headers["Cache-Control"])
                        self.assertEqual(gzip.decompress(response.read()), Path(name).read_bytes())
                    with opener.open(f"http://127.0.0.1:{srv.server_port}/{name}", timeout=4) as response:
                        self.assertEqual(response.headers["Cache-Control"], "no-cache")
                    with self.assertRaises(HTTPError) as stale:  # another release's name
                        opener.open(f"http://127.0.0.1:{srv.server_port}/{name}?v=0123456789ab", timeout=4)
                    with stale.exception as response:
                        self.assertEqual((response.code, response.headers["Cache-Control"]), (404, "no-store"))
                page = page_bytes(Namespace(mode="demo", chart=srv.chart))
                for name in ("chart.js", "chart.css"):
                    self.assertIn(f'"/{name}?v={chart_version(srv.chart)}"'.encode(), page)
                for path, status in (("asr/zh_10s.wav", 200), ("asr/%2e%2e%2fREADME.md", 404), ("asr/nope.wav", 404)):
                    try:
                        response = opener.open(f"http://127.0.0.1:{srv.server_port}/testdata/{path}", timeout=4)
                    except HTTPError as exc:
                        response = exc
                    with response:
                        self.assertEqual(response.status, status, path)
                token = call("session")["token"]
                sent = dict(role="rec", name="mine.png",
                            data=base64.b64encode(testdata.load("rec")["value"]).decode())
                with patch.object(testdata, "UPLOADS", Path(root)/"up"):
                    self.assertEqual(call("upload", sent, token)["name"], "mine.png")
                    self.assertEqual(call("upload", dict(role="rec", name="mine.png"), token)["removed"], "mine.png")
                    call("upload", dict(role="rec", name="line_zh.png"), token, 400)
                srv.samples = Path(root)/"host.jsonl"
                self.assertTrue(call("sampling", {"paused": True}, token)["paused"])
                self.assertTrue(srv.samples.with_suffix(".paused").exists())
                self.assertFalse(call("sampling", {"paused": False}, token)["paused"])
                self.assertFalse(srv.samples.with_suffix(".paused").exists())
                now = time.time_ns()//1000000
                srv.samples.write_text("".join(json.dumps(dict(source=s, ts=now-ago))+"\n" for s, ago in
                                              (("dram", 40000), ("dram", 20000), ("svc", 2000), ("npu", 1000))))

                def sampled(query=""):
                    with opener.open(f"http://127.0.0.1:{srv.server_port}/samples{query}", timeout=4) as response:
                        data = json.loads(response.read())
                    return data["since"], [now-p["ts"] for p in data["points"]]

                self.assertEqual(sampled(), (None, [20000, 1000]))
                self.assertEqual(sampled(f"?since={now-20000}"), (now-20000, [1000]))
                self.assertEqual(sampled(f"?since={now-1000}"), (now-1000, []))
                for stale in (now-31000, now+60000, "x"):  # too old, a clock that stepped back, junk
                    self.assertEqual(sampled(f"?since={stale}"), (None, [20000, 1000]))
                srv.samples.unlink()
                other = call("session")["token"]
                route = srv.catalog.baseline
                plan = dict(route=route, kind="build", modality="sample", index=None)
                self.assertEqual(call("preview", plan, token)["services"], [])
                build = dict(kind="build", sample=True, route=route)
                call("start", build, token, 400)
                stop = dict(id="B70/vLLM", action="stop", confirm=True)
                # No password: a page request reaches the service lookup, which rejects the unknown id.
                call("service", stop, token, 400)
                trial = call("trial", dict(plan, services=[]), token)
                self.assertNotIn("token", trial)
                self.assertIn("save", trial["chain"]["ms"])
                self.assertEqual(call("session", token=token)["indexes"], {})
                self.assertFalse(any(srv.desk.sessions[token].root.iterdir()))
                prepared = call("prepare", dict(plan, services=[]), token)["token"]
                repeated = call("prepare", dict(plan, services=[]), token)
                self.assertEqual(repeated["token"], prepared)
                self.assertTrue(repeated["reused"])
                self.assertEqual(call("session", token=token)["jobs"], [])
                build["prepared"] = prepared
                call("start", build, other, 400)
                job = done(call("start", build, token, 202)["id"], token)
                self.assertEqual(set(job["summary"]), {"total_ms", "pages_s", "chunks_s"})
                index = job["created"]
                online = dict(plan, kind="ask", modality="text", index=index)
                call("preview", online, other, 400)
                trial = call("trial", dict(online, services=[]), token)
                self.assertTrue({"query_embedding", "plan", "terms", "answer", "rerank", "recall"}
                                <= trial["chain"]["ms"].keys())
                prepared = call("prepare", dict(online, services=[]), token)["token"]
                query = dict(kind="ask", index=index, route=route, prepared=prepared,
                             question="2030-04-08", total=1, parallel=1, warm=0)
                call("start", dict(query, kind="bench"), token, 400)
                answer = done(call("start", query, token, 202)["id"], token)
                self.assertEqual(answer["summary"]["ok"], 1)
                srv.desk.sessions[token].prepared["ask"]["until"] = 0
                call("start", query, token, 400)
                self.assertEqual(list(call("session", token=token)["indexes"]), [index])
            finally:
                srv.shutdown()
                worker.join()
                for session in srv.desk.sessions.values():
                    session.tmp.cleanup()


class HistoryTests(unittest.TestCase):
    """Finished tasks outlive the process that ran them."""

    def test_kept_bounded_and_read_back(self):
        import tempfile
        from pathlib import Path
        from workbench import Job, Workbench, load_results

        with tempfile.TemporaryDirectory() as folder:
            desk = Workbench(Path(folder)/"ws", 4)
            desk.history = Path(folder)/"task-history"
            jobs = []
            for number in range(52):
                job = Job(dict(kind="ask"))
                with patch("workbench.time.time", return_value=1000+number):
                    desk.remember(job, "done")
                jobs.append(job)
            again = Workbench(Path(folder)/"ws", 4)
            again.history = desk.history
            listed = again.remembered()
            self.assertEqual([r["id"] for r in listed], [j.id for j in jobs[:1:-1]])
            self.assertEqual(again.recall(jobs[-1].id)["status"], "done")
            self.assertIsNone(again.recall(jobs[0].id))
            self.assertIsNone(again.recall("../secrets"))
            # a pinned record outlives the limit; names, pins and deletion are kept by the platform
            old = listed[-1]["id"]
            again.change_record(dict(list="task", id=old, pinned=True))
            again.change_record(dict(list="task", id=old, label=" 基线 "))
            for number in range(3):
                with patch("workbench.time.time", return_value=2000+number):
                    again.remember(Job(dict(kind="ask")), "done")
            kept = {r["id"]: r for r in again.remembered()}
            self.assertEqual((kept[old]["label"], kept[old]["pinned"], len(kept)), ("基线", True, 51))
            again.change_record(dict(list="task", id=old, delete=True))
            self.assertIsNone(again.recall(old))
            again.results = Path(folder)/"probe-results.jsonl"
            again.results.write_text('{"id": "%s"}\nbroken\n{"id": "%s"}\n' % ("a"*20, "b"*20), encoding="utf-8")
            again.change_record(dict(list="test", id="a"*20, pinned=True))
            self.assertEqual([r["id"] for r in load_results(again.results, 1, again.marks())], ["b"*20, "a"*20])
            again.change_record(dict(list="test", id="b"*20, delete=True))
            self.assertEqual([r["id"] for r in load_results(again.results, marks=again.marks())], ["a"*20])
            for bad in (dict(list="task", id="../x", pinned=True), dict(list="run", id="a"*20, pinned=True),
                        dict(list="test", id="a"*20), dict(list="test", id="c"*20, delete=True)):
                with self.assertRaises(InputError):
                    again.change_record(bad)


