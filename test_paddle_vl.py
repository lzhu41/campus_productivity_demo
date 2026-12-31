import base64
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import container_broker
import extra_models
from ingest import InputError
import library
import native_pool
import paddle_vl
import std_ocr
import vllm_pooling


class RecogniserTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("httpx"), "httpx required")
    def test_a_failed_recognition_leaves_the_inference_thread_running(self):
        import httpx
        import queue
        from concurrent.futures import Future

        import ir_worker
        request = httpx.Request("POST", "http://x")
        replies = [httpx.Response(500, request=request), httpx.ReadTimeout("late"),
                   httpx.Response(200, json={}, request=request),
                   httpx.Response(200, json={"choices": [{"message": {"content": "字"}}]}, request=request)]

        def post(*args, **kwargs):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        read = extra_models.recogniser(mock.Mock(ready=dict(url="http://x")))
        jobs, futures = queue.Queue(), [Future() for _ in range(4)]
        with mock.patch.object(httpx, "post", post):
            threading.Thread(target=ir_worker.run_jobs, args=(jobs, read, "ocrvl_ov"), daemon=True).start()
            for future in futures:
                jobs.put(((b"png",), future))
            for future in futures[:3]:
                self.assertIsInstance(future.exception(timeout=10), RuntimeError)
            self.assertEqual(json.loads(futures[3].result(timeout=10)[0]), "字")


class BackendTests(unittest.TestCase):
    def test_each_pipeline_gets_its_layout_model_and_recogniser(self):
        folder = Path("/w/paddleocr-vl")
        self.assertEqual(paddle_vl.backend(folder, "GPU.0", "ocr_vl"),
                         (folder/"PP-DocLayoutV4", ("ov", folder/"base", "GPU.0")))
        self.assertEqual(paddle_vl.backend(folder, "CPU", "ocr_vl"), (folder/"PP-DocLayoutV4", ("proxy",)))
        self.assertEqual(paddle_vl.backend(folder, "GPU.0", "ocrvl_ov")[1], ("server", folder/"base", "GPU.0"))
        self.assertEqual(paddle_vl.backend(folder, "GPU.1", "ocr_vlov"),
                         (folder/paddle_vl.OV_LAYOUT, ("zhaohb", folder/"base", "GPU.1")))

    def test_both_are_whole_pipelines_of_a_build(self):
        self.assertEqual([library.WHOLE[impl] for impl in ("vl", "vlov")], ["ocr_vl", "ocr_vlov"])
        for kind in ("ocr_vl", "ocr_vlov", "vllm_ocrvl"):
            self.assertIn(kind, extra_models.KINDS)
            self.assertIn(kind, extra_models.UNITS)

    def test_the_vllm_recogniser_is_a_small_b70_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            unit = container_broker.units(weights=Path(tmp))["B70/vllm_ocrvl"]
        self.assertEqual((unit.port, unit.folder), (39343, "PaddleOCR-VL-1.8-0.9B"))
        command = container_broker.command(unit, {})
        self.assertNotIn("pooling", command)
        self.assertEqual(command[command.index("--gpu-memory-utilization")+1],
                         str(vllm_pooling.MODELS["vllm_ocrvl"][2]))

    def test_a_single_model_test_sends_one_page_and_wants_text(self):
        args, check = extra_models.sample("vllm_ocrvl", dict(value=b"png"))
        self.assertEqual(args, (base64.b64encode(b"png").decode(),))
        self.assertTrue(check("文字"))
        self.assertFalse(check(""))

    def test_the_layout_process_reaches_the_recogniser_named_with_the_page(self):
        def server(name):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    self.rfile.read(int(self.headers["Content-Length"]))
                    body = json.dumps(dict(name=name, path=self.path)).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            made = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=made.serve_forever, daemon=True).start()
            self.addCleanup(made.server_close)
            self.addCleanup(made.shutdown)
            return f"http://127.0.0.1:{made.server_address[1]}/v1"

        if not importlib.util.find_spec("httpx"):
            self.skipTest("needs httpx")
        import httpx
        target = {}
        proxy = paddle_vl.forwarder(target)+"/chat/completions"
        self.assertEqual(httpx.post(proxy, json={}, trust_env=False).status_code, 503)
        for name in ("vllm", "openvino"):
            target.update(url=server(name), gate=threading.BoundedSemaphore(1))
            self.assertEqual(httpx.post(proxy, json={}, trust_env=False).json(),
                             dict(name=name, path="/v1/chat/completions"))

    def test_the_ov_recogniser_is_tested_like_the_vllm_one(self):
        self.assertTrue(extra_models.valid("ocrvl_ov", ["aGk="]))
        args, check = extra_models.sample("ocrvl_ov", dict(value=b"png"))
        self.assertEqual(args, (base64.b64encode(b"png").decode(),))
        self.assertIn("ocrvl_ov", extra_models.KINDS)
        body = vllm_pooling.ocr_body("x")
        self.assertEqual(body["messages"][0]["content"][1], dict(type="text", text="OCR:"))


class SetupTests(unittest.TestCase):
    def test_old_configurations_are_read_as_steps(self):
        old = library.ocr_setup(dict(impl="official", deploy="split", std="B70"))
        self.assertEqual(list(old["steps"]), list(std_ocr.MODELS))
        self.assertEqual(old["steps"]["std_det"], dict(device="B70"))
        self.assertEqual(library.ocr_setup(dict(impl="vl", deploy="whole", std="B70")),
                         dict(impl="vl", deploy="split", steps=dict(layout=dict(device="CPU"), vlrec=dict(device="B70"))))
        self.assertEqual(library.ocr_setup(dict(impl="vl", deploy="split", std="UHD770"))["deploy"], "whole")
        self.assertEqual(library.ocr_setup(dict(impl="vlov", std="B70"))["steps"], dict(whole=dict(device="B70")))
        self.assertEqual(library.ocr_setup(dict(impl="own", deploy="split"))["steps"], {})

    def test_each_step_names_its_own_service(self):
        steps = {kind: dict(device="CPU") for kind in std_ocr.MODELS}
        steps["std_det"] = dict(device="B70", card=1)
        setup = library.ocr_setup(dict(ocr=dict(impl="official", deploy="split", steps=steps)))
        self.assertEqual(library.ocr_services(setup)["std_det"], ("std_det", "std_det:B70"))
        self.assertEqual(library.ocr_services(setup)["std_rec"], ("std_rec", "std_rec:CPU"))
        for device, service in (("B70", ("vllm_ocrvl", "B70/vLLM/ocrvl")), ("UHD770", ("ocrvl_ov", "ocrvl_ov:UHD770"))):
            vl = dict(impl="vl", deploy="split", steps=dict(layout=dict(device="CPU"), vlrec=dict(device=device)))
            found = library.ocr_services(library.ocr_setup(dict(ocr=vl)))
            self.assertEqual(found, dict(layout=("ocr_vl", "ocr_vl:CPU"), vlrec=service))

    def test_setups_a_machine_cannot_have_are_refused(self):
        cpu = dict(device="CPU")
        for impl, deploy, steps in (
                ("vl", "split", dict(layout=cpu, vlrec=cpu)),
                ("vl", "split", dict(layout=dict(device="B70"), vlrec=dict(device="B70"))),
                ("vl", "whole", dict(whole=cpu)),
                ("vlov", "split", {}),
                ("official", "split", dict(std_det=cpu)),
                ("official", "whole", dict(whole=dict(device="TPU")))):
            with self.subTest(impl=impl, steps=steps), self.assertRaises(InputError):
                library.ocr_setup(dict(ocr=dict(impl=impl, deploy=deploy, steps=steps)))
        with self.assertRaises(InputError):
            library.ocr_setup(dict(impl="vl", std="CPU"))

    def test_a_saved_configuration_keeps_its_steps(self):
        config = dict(route=dict(doc="CPU"), image="", workers=None, pipeline="textpdf",
                      ocr=dict(impl="own", deploy="split", steps={}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            self.assertEqual(library.save_preset(path, "a", config)[0]["ocr"], config["ocr"])
            with self.assertRaises(InputError):
                library.save_preset(path, "b", dict(config, ocr=dict(impl="vl", deploy="split", steps={})))

    def test_the_recogniser_address_goes_with_each_page(self):
        client = native_pool.Client(None, "http://127.0.0.1:1/x", "secret", dict(rec_url="u", concurrency=16))
        self.assertEqual(native_pool.Pipeline(client).extra["rec_url"], "u")
        self.assertNotIn("secret", repr(client))


# answers the handshake, then a request only when told to; "hang" leaves it unanswered
FAKE_PIPELINE = """import json, sys, time
print(json.dumps(dict(ready=True)), flush=True)
for line in sys.stdin:
    if json.loads(line).get("hang"):
        time.sleep(600)
    print(json.dumps(dict(text="ok", spent={})), flush=True)
"""


class SilentPipelineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home/"venv"/"bin").mkdir(parents=True)
        fake = self.home/"fake.py"
        fake.write_text(FAKE_PIPELINE, "utf-8")
        real = std_ocr.subprocess.Popen
        for target, name, value in ((std_ocr.subprocess, "Popen", lambda command, **kw: real(
                [sys.executable, str(fake)], **kw)), (std_ocr, "REPLY_TIMEOUT", 3), (std_ocr, "CANCEL_GRACE", 0.2)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.pool = std_ocr.Pool(self.home)
        self.addCleanup(self.pool.close)

    def test_a_request_without_a_reply_is_given_up_and_the_worker_replaced(self):
        with self.assertRaisesRegex(RuntimeError, "超时"):
            self.pool.ask(dict(hang=True))
        self.assertIsNotNone(self.pool.workers[0].process.poll())
        self.assertEqual(self.pool.ask({})["text"], "ok")
        self.assertEqual(len(self.pool.workers), 2)

    def test_cancel_ends_a_request_that_does_not_return(self):
        std_ocr.REPLY_TIMEOUT = 60
        self.pool.cancel = threading.Event()
        self.assertEqual(self.pool.ask({})["text"], "ok")
        threading.Timer(0.5, self.pool.cancel.set).start()
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "取消"):
            self.pool.ask(dict(hang=True))
        self.assertLess(time.monotonic()-start, 20)
        with self.assertRaisesRegex(RuntimeError, "取消"):
            self.pool.ask({})

    def test_a_service_worker_starts_a_new_process_after_losing_one(self):
        worker = std_ocr.Worker(self.home/"venv"/"bin"/"python", self.home)
        self.addCleanup(worker.close)
        with self.assertRaisesRegex(RuntimeError, "超时"):
            worker.ask(dict(hang=True))
        self.assertEqual(worker.ask({})["text"], "ok")


if __name__ == "__main__":
    unittest.main()
