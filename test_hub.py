import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from container_broker import units as broker_units
from hub import Hub
from monitor import rotate
from provision import CONFIG, units, unit_file


class HubTests(unittest.TestCase):
    def test_deployments_are_validated_and_get_their_own_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            for bad in (("-x", "10.0.0.2", "intel"), ("A", "-oProxyCommand=id", "intel"),
                        ("A", "10.0.0.2", "a;b"), ("A", "10.239.89.51", "intel")):
                with self.assertRaises(ValueError):
                    hub.reserve(*bad)
            first = hub.reserve("358H", "10.0.0.2", "intel")
            with self.assertRaises(ValueError):
                hub.reserve("325", "10.0.0.3", "intel")  # one deployment at a time
            self.assertEqual(hub.platforms(), [])
            hub.finish(first, "就绪")
            second = hub.reserve("325", "10.0.0.3", "intel")
            self.assertEqual((first["port"], second["port"]), (8847, 8848))
            with self.assertRaises(ValueError):
                hub.reserve("other", "10.0.0.2", "intel")
            self.assertEqual(hub.platforms(), [dict(name="358H", port=8847)])
            saved = json.loads((Path(tmp)/"platforms.json").read_text("utf-8"))
            self.assertNotIn("password", json.dumps(saved))
            self.assertEqual(Hub(Path(tmp)).items[1]["state"], "中断，请重新部署")

    def test_the_model_table_decides_what_a_platform_gets(self):
        import model_catalog
        ids = lambda kind, config={}, name="x": [e["id"] for e in model_catalog.selected(config, name, kind)]
        self.assertIn("bline", ids("b70"))
        self.assertNotIn("bline", ids("igpu"))
        self.assertNotIn("llm_9b_int4", ids("b70"))
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            hub.save_table(dict(defaults=dict(igpu=["tts"]), platforms={"A": []}))
            config = model_catalog.load(hub.models)
            self.assertEqual(ids("igpu", config), ["base", "tts"])
            self.assertEqual(ids("igpu", config, "A"), ["base"])
            self.assertEqual(ids("b70", config, "A"), ["base", "llm_vllm"])  # required ones stay
            with self.assertRaises(ValueError):
                hub.save_table(dict(platforms={"A": ["no-such-model"]}))

    def test_a_missing_required_model_fails_the_deployment(self):
        from unittest import mock
        import provision
        entry = lambda required: dict(id="m", title="m", precision="", memory=0, size=1, required=required,
                                      parts=[dict(kind="dir", path="models/x")])

        def run(host, script, timeout=900):
            return "64\n" if "MemTotal" in script else "900\n" if script.startswith("df") else ""
        for required in (False, True):
            with mock.patch.object(provision, "run", run), mock.patch.object(provision, "BARN", {}), \
                    mock.patch.object(provision.model_catalog, "selected", lambda *a: [entry(required)]):
                if required:
                    with self.assertRaises(provision.Failed):
                        provision.install_models("h", "/r", None, "x", False)
                else:
                    self.assertEqual(provision.install_models("h", "/r", None, "x", False), [])

    def test_a_required_service_that_does_not_come_up_is_reported(self):
        import contextlib
        import io
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from unittest import mock
        import provision
        script = provision.START.split("<<'PY'\n")[1].rsplit("PY\n", 1)[0]
        row = lambda ident, state, managed=True: dict(id=ident, state=state, managed=managed)

        def outcome(*looks, large=False):
            left = list(looks)

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def reply(self, value):
                    data = json.dumps(value).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def do_POST(self):
                    self.rfile.read(int(self.headers["Content-Length"]))
                    self.reply(dict(token="t"))

                def do_GET(self):
                    self.reply(dict(services=left.pop(0) if len(left) > 1 else left[0]))
            with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                out = io.StringIO()
                with mock.patch.object(time, "sleep", lambda s: None), contextlib.redirect_stdout(out), \
                        mock.patch.dict(os.environ, CAMPUS_LARGE=str(int(large))):
                    exec(script.replace("127.0.0.1:48860", f"127.0.0.1:{server.server_address[1]}"), {})
                server.shutdown()
            return out.getvalue()
        card = row("B70/OVMS/embed", "fault")
        slow = [row("CPU/OVMS/embed", "loading"), card]
        ready = [row("CPU/OVMS/embed", "online"), card, row("x/OVMS/npu", "stopped", False)]
        said = outcome([], slow, ready)
        self.assertNotIn("REQUIRED-FAILED", said)
        self.assertIn("必需 1/1 就绪；可选 0/1；本机硬件不适用 1", said)
        self.assertIn("REQUIRED-FAILED B70/vLLM", outcome([row("B70/vLLM", "fault")], large=True))
        self.assertIn("REQUIRED-FAILED CPU/OVMS/embed", outcome(slow))
        # A broker that cannot speak for the services is not the same as services not for this hardware.
        embed, llm = row("CPU/OVMS/embed", "online"), row("B70/vLLM", "online")
        lost = lambda r, state="fault": dict(r, state=state, managed=False, unknown=True)
        for looks in ([[lost(embed), lost(llm)]], [[lost(embed, "loading"), llm]],
                      [[embed, llm, row("CPU/OVMS/rerank", "loading")], [embed, llm]],
                      [[dict(embed, state="loading"), llm], [lost(embed), llm]],
                      [[embed, dict(llm, state="loading")], [embed]], [[embed]], [[]]):
            said = outcome(*looks, large=True)
            self.assertIn("REQUIRED-FAILED", said, looks)
            self.assertNotIn("必需 0/0", said)
        self.assertIn("状态无法确认", outcome([lost(embed), llm], large=True))
        self.assertNotIn("REQUIRED-FAILED", outcome([lost(embed), llm], [embed, llm], large=True))
        # The broker comes back and the required service turns out to be stopped: it is started and waited for.
        stopped, loading = dict(embed, state="stopped"), dict(embed, state="loading")
        said = outcome([lost(embed), llm], [lost(embed), llm], [stopped, llm], [loading, llm], [embed, llm], large=True)
        self.assertIn("started CPU/OVMS/embed", said)
        self.assertNotIn("REQUIRED-FAILED", said)
        self.assertIn("必需 2/2 就绪", said)
        self.assertIn("REQUIRED-FAILED CPU/OVMS/embed", outcome([lost(embed), llm], [stopped, llm], [loading, llm], large=True))
        unfit = row("B70/vLLM", "fault", False)
        said = outcome([embed, unfit, row("NPU/OVMS/asr", "stopped", False)])
        self.assertIn("必需 1/1 就绪；可选 0/0；本机硬件不适用 2", said)
        self.assertNotIn("REQUIRED-FAILED", said)

    def test_an_incomplete_model_folder_is_copied_again(self):
        import model_catalog
        from provision import whole
        parts = {e["id"]: e["parts"][0] for e in model_catalog.ITEMS if e["id"].startswith("qwen3vl")}
        self.assertEqual(whole("/r/models_extra/qwen3vl_embedding", parts["qwen3vl_embedding"]),
                         "/r/models_extra/qwen3vl_embedding/image/1/model.bin")
        self.assertTrue(whole("/r/x", parts["qwen3vl_reranker"]).endswith(".npy"))
        self.assertEqual(whole("/r/x", {}), "/r/x")

    def test_datasets_never_stop_an_update(self):
        from unittest import mock
        import provision
        target = "intel@10.0.0.2"

        def fake(p1_down=False, p1_has=("all",)):
            calls = []

            def run(host, script, timeout=900):
                calls.append((host, script))
                if host == provision.HAND_BUILT:
                    if p1_down:
                        raise provision.Failed("ssh: connect to host timed out")
                    return " ".join(p1_has) if "ls -d" in script else "10\n"
                return "base_txt\n" if script.startswith("mkdir") else "900000\n"
            return calls, run

        for kwargs in (dict(p1_down=True), dict(p1_has=())):
            calls, run = fake(**kwargs)
            with mock.patch.object(provision, "run", run), mock.patch.object(provision, "stream") as stream:
                provision.copy_datasets(target, "/r")
            stream.assert_not_called()
        calls, run = fake()
        with mock.patch.object(provision, "run", run), mock.patch.object(provision, "stream") as stream:
            provision.copy_datasets(target, "/r")
        self.assertIn("tar -C /r/datasets/.incoming -xf -", stream.call_args[0][1][-1])
        self.assertIn("all", stream.call_args[0][0][-1])
        self.assertNotIn("multi_modal", stream.call_args[0][0][-1])  # P1 lacks it
        self.assertTrue(any("df -BM --output=avail /r " in s for h, s in calls if h == target))
        calls, run = fake()
        with mock.patch.object(provision, "run", run), \
                mock.patch.object(provision, "stream", side_effect=provision.Failed("broken")):
            provision.copy_datasets(target, "/r")
        self.assertIn("rm -rf /r/datasets/.incoming", calls[-1][1])

    @unittest.skipUnless(shutil.which("bash") and os.name == "posix", "bash required")
    def test_read_only_datasets_from_p1_move_in(self):
        from unittest import mock
        import provision
        with tempfile.TemporaryDirectory() as root:
            def run(host, script, timeout=900):
                if host == provision.HAND_BUILT:
                    return "all" if "ls -d" in script else "10\n"
                return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout

            def unpack(*_):
                folder = Path(root)/"datasets"/".incoming"/"all"
                (folder/"sub").mkdir(parents=True)
                (folder/"sub"/"a.txt").write_text("x")
                (folder/"sub").chmod(0o555)
                folder.chmod(0o555)
            with mock.patch.object(provision, "run", run), mock.patch.object(provision, "stream", unpack):
                provision.copy_datasets("intel@10.0.0.2", root)
            moved = Path(root)/"datasets"/"all"
            self.assertEqual((moved/"sub"/"a.txt").read_text(), "x")
            self.assertEqual(moved.stat().st_mode & 0o777, 0o555, "kept as P1 has it")
            self.assertFalse((Path(root)/"datasets"/".incoming").exists())
            moved.chmod(0o755)
            (moved/"sub").chmod(0o755)

    def test_generated_config_and_units(self):
        import tomllib
        config = tomllib.loads(CONFIG)
        self.assertTrue(config["llm"]["url"].startswith("http://127.0.0.1:39127/"))
        commands = units("/home/u/campus_demo")
        self.assertNotIn("--allow-b70", commands["campus-unified-broker"])
        self.assertIn("Restart=always", unit_file(commands["campus-unified"], "/home/u/campus_demo/app"))


class LocalLlmTests(unittest.TestCase):
    def test_a_local_llm_replaces_the_b70_unit(self):
        self.assertIn("B70/llm", broker_units())
        local = broker_units(igpu_llm=True)
        self.assertNotIn("B70/llm", local)
        unit = local["UHD770/llm"]
        self.assertEqual((unit.device, unit.port, unit.folder), ("UHD770", 39127, "llm"))


class OrderTests(unittest.TestCase):
    def test_tags_keep_the_dragged_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            hub.items = [dict(name=n, port=i, state="就绪") for i, n in enumerate("abc")]
            hub.reorder(["c", "a"])
            self.assertEqual([p["name"] for p in Hub(Path(tmp)).platforms()], ["c", "a", "b"])
            for bad in ("abc", ["a", "a"], [1]):
                with self.assertRaises(ValueError):
                    hub.reorder(bad)


class RotationTests(unittest.TestCase):
    def test_sample_file_is_rotated_past_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"host.jsonl"
            log = path.open("a", encoding="utf-8")
            log.write("x"*10)
            log = rotate(log, path, 100)
            self.assertFalse(path.with_name("host.jsonl.1").exists())
            log.write("x"*100)
            log = rotate(log, path, 100)
            log.close()
            self.assertEqual((path.stat().st_size, path.with_name("host.jsonl.1").stat().st_size), (0, 110))


if __name__ == "__main__":
    unittest.main()
