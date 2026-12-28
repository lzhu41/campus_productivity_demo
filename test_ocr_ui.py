"""Optional browser regression: install Playwright and Chromium, or set BROWSER_CHANNEL=msedge."""
import os
from pathlib import Path
import unittest

from workbench import profile

try:
    from playwright.sync_api import sync_playwright
except ModuleNotFoundError:
    sync_playwright = None

llm_roles = ("plan", "terms", "answer")


@unittest.skipUnless(sync_playwright, "optional Playwright browser test")
class OcrUi(unittest.TestCase):
    def test_one_row_per_model_start_stop(self):
        profiles = profile("demo", {})
        options = {"doc": {}, "query_embedding": {}}
        services = []
        for device, name in (("CPU", "CPU"), ("UHD770", "Intel UHD 770")):
            model = ["BAAI/bge", "INT8", "-", 1, "OVMS", name]
            for role in options:
                options[role][device] = dict(device=device, profile=model, model=True, state="ready")
            services.append(dict(id=f"{device}/OVMS/embedding", name=f"{device}/OVMS/embedding",
                                 device=device, choice=device, model=model[0], precision="INT8",
                                 framework="OVMS", roles=list(options), node="P1", state="online",
                                 managed=True, warmed=False, busy=False, reason="",
                                 url="http://127.0.0.1:39121/v3/embeddings"))
        session = dict(profile=profiles, options=options, inventory={}, token="fixture", limit=4,
                       choices={k: ["CPU"] for k in options}, jobs=[], indexes={}, index_models={})
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
            page = browser.new_page(viewport={"width": 375, "height": 850})
            page.set_default_timeout(5000)
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            page.route("**/workbench.js", lambda r: r.fulfill(path="workbench.js"))
            page.route("**/deployment.js", lambda r: r.fulfill(path="deployment.js"))
            page.route("**/library.js", lambda r: r.fulfill(content_type="text/javascript", body=""))
            page.route("**/load.js", lambda r: r.fulfill(path="load.js"))
            page.route("**/board", lambda r: r.fulfill(json=dict(list=[], active=None, combos=[])))
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/topology", lambda r: r.fulfill(json=dict(total=4, p=4, e=0, cores=[])))
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=services, observed_at=1700000000000, operator=False)))
            actions = []

            def action(r):
                actions.append(r.request.post_data_json)
                r.fulfill(json={"message": "ok"})

            page.route("**/service", action)
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceQuick:enabled")
            self.assertEqual(page.locator("#serviceList .svcRow").count(), 2)
            self.assertEqual(page.locator("[data-endpoint]").count(), 2)
            self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
            page.wait_for_selector("#serviceStop:enabled")
            page.evaluate("window.confirm = () => false")
            page.click("#serviceStop")
            self.assertFalse(actions)
            page.evaluate("window.confirm = () => true")
            page.locator(".svcAct").nth(1).click()
            page.wait_for_selector("#serviceStop:enabled")
            self.assertEqual(actions[-1], dict(id="UHD770/OVMS/embedding", action="stop", confirm=True))
            services[0]["state"] = "stopped"
            page.evaluate("refreshServices()")
            page.locator(".svcAct").first.click()
            page.wait_for_selector("#serviceStart:enabled")
            self.assertEqual(actions[-1], dict(id="CPU/OVMS/embedding", action="start", confirm=True))
            # the chain models are picked in 01, one row per step
            self.assertEqual(page.locator("#chainRows .chainRow:not(.head)").count(), 2)
            page.select_option('[data-chain-role="query_embedding"] select', "CPU/OVMS/embedding")
            self.assertEqual(page.evaluate("route().query_embedding"), "CPU")
            self.assertEqual(page.evaluate("JSON.parse(localStorage.chainRoute).query_embedding"), "CPU")
            browser.close()

    def page_for(self, pw, session, services, board):
        """The page on fixtures; every request is answered here, so none reaches the network."""
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(5000)
        page.route("**/*", lambda r: r.fulfill(status=404, body=""))
        page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
        for name in ("workbench.js", "deployment.js", "load.js"):
            page.route("**/"+name, (lambda path: lambda r: r.fulfill(path=path))(name))
        page.route("**/library.js", lambda r: r.fulfill(content_type="text/javascript", body=""))
        page.route("**/session", lambda r: r.fulfill(json=session))
        page.route("**/topology", lambda r: r.fulfill(json=dict(total=4, p=4, e=0, cores=[])))
        page.route("**/services", lambda r: r.fulfill(json=dict(
            services=services, observed_at=1700000000000, operator=False)))

        def on_board(r):
            if r.request.method == "POST" and r.request.post_data_json.get("action") == "add":
                board["list"].append(r.request.post_data_json["id"])
            r.fulfill(json=board)

        page.route("**/board", on_board)
        return browser, page

    def test_a_pick_outside_the_list_joins_it_and_stays(self):
        profiles = profile("demo", {})
        options = {"doc": {}, "query_embedding": {}}
        services = []
        for device, name, state in (("CPU", "CPU", "online"), ("UHD770", "Intel UHD 770", "stopped")):
            model = ["BAAI/bge", "INT8", "-", 1, "OVMS", name]
            for role in options:
                options[role][device] = dict(device=device, profile=model, model=True, state="ready")
            services.append(dict(id=f"{device}/OVMS/embedding", name=f"{device}/OVMS/embedding",
                                 device=device, choice=device, model=model[0], precision="INT8",
                                 framework="OVMS", roles=list(options), node="P1", state=state,
                                 managed=True, warmed=False, busy=False, reason="", url=""))
        session = dict(profile=profiles, options=options, inventory={}, token="fixture", limit=4,
                       choices={k: ["CPU"] for k in options}, jobs=[], indexes={}, index_models={})
        board = dict(list=["CPU/OVMS/embedding"], active=None, combos=[])
        with sync_playwright() as pw:
            browser, page = self.page_for(pw, session, services, board)
            page.goto("http://fixture/")
            page.wait_for_selector('[data-chain-role="query_embedding"] select')
            self.assertEqual(page.evaluate("route().query_embedding"), "CPU")
            # the iGPU model is offered under "adds to the list"; picking it must not snap back
            page.select_option('[data-chain-role="query_embedding"] select', "UHD770/OVMS/embedding")
            self.assertEqual(page.evaluate("route().query_embedding"), "UHD770")
            page.wait_for_function("board.list.includes('UHD770/OVMS/embedding')")
            page.evaluate("refreshServices()")
            self.assertEqual(page.evaluate("route().query_embedding"), "UHD770")
            self.assertEqual(page.evaluate("JSON.parse(localStorage.chainRoute).query_embedding"), "UHD770")
            self.assertEqual(page.input_value('[data-chain-role="query_embedding"] select'),
                             "UHD770/OVMS/embedding")
            browser.close()

    def test_a_multimodal_library_asks_with_the_runtime_models_picked_in_01(self):
        profiles = profile("demo", {})
        options = {"query_embedding": {}, "rerank": {}}
        for role in options:
            options[role]["CPU"] = dict(device="CPU", profile=profiles[role], model=False, state="ready")
        for role in llm_roles:
            options[role] = {"CPU": dict(device="CPU", profile=profiles[role], model=False, state="ready")}
        services = []
        for key, device, state in (("vl_embedding", "UHD770", "online"), ("vl_rerank", "UHD770", "online"),
                                   ("vl_rerank", "NPU", "stopped")):
            services.append(dict(id=f"{key}:{device}", name=f"{key}:{device}", device=device,
                                 choice=f"{key}:{device}", model=f"Qwen3-VL-{key}", precision="INT8",
                                 framework="OpenVINO Runtime", roles=[key], pictures=True, node="P1",
                                 state=state, managed=True, warmed=False, busy=False, reason="", url=""))
        session = dict(profile=profiles, options=options, inventory={}, token="fixture", limit=4,
                       choices={k: ["CPU"] for k in options}, jobs=[], indexes={"mm": "Pictures"},
                       index_models={"mm": ["Qwen3-VL-vl_embedding", "INT8"]},
                       index_pipelines={"mm": "multimodal"})
        board = dict(list=[s["id"] for s in services], active=None, combos=[])
        with sync_playwright() as pw:
            browser, page = self.page_for(pw, session, services, board)
            previews = []

            def preview(r):
                previews.append(r.request.post_data_json)
                r.fulfill(json=dict(services=[], unsupported=[]))

            page.route("**/preview", preview)
            page.goto("http://fixture/")
            page.wait_for_selector('[data-chain-role="vl_rerank"] select')
            self.assertEqual(page.input_value('[data-chain-role="vl_rerank"] select'), "vl_rerank:UHD770")
            page.select_option("#index", "mm")
            page.evaluate("syncSteps()")
            # no B70 and no vLLM: the iGPU Runtime models picked in 01 make the chain ready
            page.wait_for_selector("#onlineWarm:enabled")
            self.assertNotIn("未就绪", page.inner_text("#onlineNext"))
            with page.expect_request("**/preview"):
                page.click("#onlinePreview")
            self.assertEqual(previews[-1]["vl"], {"vllm_vl_embedding": "vl_embedding:UHD770",
                                                  "vllm_vl_rerank": "vl_rerank:UHD770"})
            # once 01's pick is offline, asking is locked again
            services[0]["state"] = "stopped"
            page.evaluate("refreshServices()")
            page.wait_for_selector("#onlineWarm:disabled")
            self.assertIn("未就绪", page.inner_text("#onlineNext"))
            # pictures on the NPU are offered with the warning that they are unproven there
            self.assertIn("图文未验证", page.inner_text("#serviceList"))
            self.assertTrue(page.is_hidden("#serviceRisk"))
            page.click('[data-endpoint="vl_rerank:NPU"]')
            page.wait_for_selector("#serviceRisk:visible")
            self.assertIn("358H", page.inner_text("#serviceRisk"))
            browser.close()

    def test_editor_and_nested_spans(self):
        profiles = profile("demo", {})
        options = {}
        services = []
        for role in ("det", "rec"):
            options[role] = {}
            for device, name in (("CPU", "CPU"), ("UHD770", "Intel UHD 770")):
                model = [f"PP-OCRv5 mobile {role}", "FP16 mixed IR", "-", 0.01, "OVMS", name]
                options[role][device] = dict(device=device, profile=model, model=True, state="start")
                services.append(dict(id=f"{role}-{device}", name=f"{role} {device}", device=device,
                                     choice=device, model=model[0], precision=model[1], framework=model[4],
                                     roles=[role], node="P1", state="online", managed=False,
                                     warmed=False, busy=False, reason="Shared", url="http://127.0.0.1:8000"))
        session = dict(profile=profiles, options=options, inventory={}, limit=4, token="fixture",
                       choices={k: list(v) for k, v in options.items()}, jobs=[], indexes={}, index_models={})
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
            page = browser.new_page()
            page.set_default_timeout(4000)
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            page.route("**/workbench.js", lambda r: r.fulfill(path="workbench.js"))
            page.route("**/deployment.js", lambda r: r.fulfill(content_type="text/javascript", body=""))
            page.route("**/library.js", lambda r: r.fulfill(content_type="text/javascript", body=""))
            page.route("**/load.js", lambda r: r.fulfill(path="load.js"))
            page.route("**/board", lambda r: r.fulfill(json=dict(list=[], active=None, combos=[])))
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=services, operator=False, observed_at=1700000000000)))
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceQuick:enabled")
            self.assertTrue(page.is_disabled("#serviceStop"))
            self.assertIn("Shared", page.get_attribute("#serviceStop", "title"))
            self.assertEqual(page.input_value("#serviceDuration"), "20")
            page.fill("#serviceDuration", "301")
            self.assertTrue(page.is_disabled("#serviceLatency"))
            self.assertTrue(page.is_enabled("#serviceQuick"))
            page.fill("#serviceDuration", "2")
            self.assertTrue(page.evaluate("""async () => {
                const root = document.querySelector('#serviceList'), row = root.querySelector('button');
                root.style.maxHeight='50px';
                row.focus();root.scrollTop=20;
                const y=scrollY,top=root.scrollTop,card=document.querySelector('[data-stage=ocr]');
                await refreshServices();
                return root.scrollTop===top && top>0 && scrollY===y && row===document.activeElement
                       && card===document.querySelector('[data-stage=ocr]');
            }"""))
            card = page.locator('[data-stage="ocr"]')
            card.wait_for()
            self.assertEqual(page.locator("#offline article").count(), 6)
            self.assertEqual(page.locator("#offline svg").count(), 5)
            self.assertEqual(page.locator("#online article").count(), 8)
            for width, columns in ((1440, 6), (1024, 3), (375, 1)):  # without the library card's PDF tools
                page.set_viewport_size(dict(width=width, height=900))
                xs = page.locator("#offline article").evaluate_all("a=>a.map(n=>n.offsetLeft)")
                self.assertEqual(len(set(xs)), columns)
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
            page.evaluate("preset({det:'CPU',rec:'UHD770'})")  # what the OCR rows of 01 pick
            card.click()
            page.click('[data-role="rec"]')
            self.assertIn("iGPU", page.inner_text("#nodeModel"))
            page.click('[data-role="det"]')
            self.assertIn("CPU", page.inner_text("#nodeModel"))
            self.assertEqual(page.locator("#editor select#model, #editor select#engine").count(), 0)
            page.keyboard.press("Escape")
            self.assertIn("iGPU", card.inner_text())
            card.press("Enter")
            page.click('[data-role="rec"]')
            page.select_option("#metric", "throughput")
            self.assertEqual(page.input_value("#duration"), "20")
            page.fill("#duration", "1.5")
            self.assertTrue(page.is_disabled("#minute"))
            page.fill("#duration", "2")
            page.evaluate("refreshServices()")
            self.assertEqual(page.input_value("#duration"), "2")
            page.route("**/start", lambda r: r.fulfill(status=409, json={"error": "busy"}))
            with page.expect_request("**/start") as request:
                page.click("#minute")
            self.assertEqual(request.value.post_data_json, dict(kind="probe", role="rec", mode="throughput",
                             parallel=2, duration_s=2, route=dict(det="CPU", rec="UHD770")))
            self.assertEqual(request.value.headers["x-campus-ui"], "1")
            page.wait_for_selector("#nodeError:not(:empty)")
            page.keyboard.press("Escape")
            page.evaluate("""() => {
              const nodes={ocr:{state:'done',ms:42},det:{state:'done',ms:10},rec:{state:'failed',ms:20}};
              flow(offline,nodes);
            }""")
            self.assertEqual(card.get_attribute("class"), "failed")
            self.assertIn("42 ms", card.locator("em").inner_text())
            page.evaluate("flow(offline,{ocr:{state:'running'},rec:{state:'running'}})")
            self.assertIn("运行", card.locator(".ocrPart").last.inner_text())
            page.evaluate("flow(offline,{ocr:{state:'skipped'},det:{state:'skipped'},rec:{state:'skipped'}})")
            self.assertIn("1 跳过 / 6", page.inner_text("#offProgress"))
            page.evaluate("flow(offline,{},true)")
            self.assertEqual(page.locator("#offline .reuse").get_attribute("data-stage"), "index")
            page.click('[data-endpoint="rec-CPU"]')
            with page.expect_request("**/start") as request:
                page.click("#serviceQuick")
            self.assertEqual(request.value.post_data_json, dict(kind="probe", role="rec",
                             route=dict(det="CPU", rec="CPU")))
            page.wait_for_selector("#serviceQuick:enabled")
            for selector, metric, n in (("#serviceLatency", "latency", 1),
                                        ("#serviceThroughput", "throughput", 4)):
                with page.expect_request("**/start") as request:
                    page.click(selector)
                self.assertEqual(request.value.post_data_json, dict(kind="probe", role="rec",
                                 mode=metric, parallel=n, duration_s=2, route=dict(det="CPU", rec="CPU")))
                page.wait_for_selector("#serviceQuick:enabled")
            self.assertEqual(page.evaluate("route().rec"), "UHD770")
            # a finished test of another device must not leave 02 showing it instead of the draft
            tested = dict(id="p1", kind="probe", status="done", phase="done", options=dict(role="rec"), rows=[],
                          profile=dict(profiles, rec=profiles["rec"][:5]+["OTHER-DEVICE"]), summary={},
                          route=dict(det="CPU", rec="CPU"))
            page.route("**/start", lambda r: r.fulfill(json={"id": "p1"}))
            page.route("**/poll", lambda r: r.fulfill(json={"job": tested}))
            page.route("**/session", lambda r: r.fulfill(json=dict(session, jobs=[])))
            page.click('[data-endpoint="rec-CPU"]')
            page.click("#serviceQuick")
            page.wait_for_function("retained && retained.id==='p1' && !current")
            self.assertNotIn("OTHER-DEVICE", page.inner_text("#offline"))
            self.assertEqual(page.evaluate("route().rec"), "UHD770")
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/start", lambda r: r.fulfill(status=409, json={"error": "busy"}))
            page.wait_for_selector("#serviceQuick:enabled")
            services[-1]["state"] = "stopped"
            page.evaluate("refreshServices()")
            card.click()
            page.click('[data-role="rec"]')
            self.assertIn("未启动", page.inner_text("#nodeModel"))
            self.assertTrue(page.is_disabled("#quick"))
            self.assertEqual(page.evaluate("route().rec"), "UHD770")
            page.keyboard.press("Escape")
            for role in ("doc", "query_embedding", "plan", "answer", "terms", "rerank"):
                options[role] = {"CPU": dict(device="CPU", profile=profiles[role], state="ready", model=False)}
                session["choices"][role] = ["CPU"]
            calls = []

            def preflight(r):
                calls.append(r.request.url.rsplit("/", 1)[1])
                r.fulfill(json=dict(services=[], unsupported=[], token="prepared", ttl=60,
                                    chain=dict(ms=dict(total=2), counts={}, internal_ms={})))

            for path in ("preview", "trial", "prepare"):
                page.route("**/" + path, preflight)
            page.reload()
            page.click("#offlineCheck summary")
            page.wait_for_selector("#offlineTrial:enabled")
            self.assertTrue(page.is_visible("#noIndex"))
            page.click("#offlineTrial")
            page.wait_for_selector("#offlineWarm:enabled")
            page.click("#offlineWarm")
            page.wait_for_function("steps.offline.prepared === 'prepared'")
            self.assertEqual(page.locator("#offlineRun, #files").count(), 0, "one place builds: the library card")
            self.assertEqual(calls, ["preview", "trial", "preview", "prepare"])
            # a built library arrives as a session index
            page.evaluate("""spec => {
              info.index_models={built:spec};info.indexes={built:'Sample'};indexes(info.indexes,'built');
            }""", profiles["query_embedding"][:2])
            page.wait_for_selector("#onlineWarm:enabled")
            self.assertEqual(page.input_value("#index"), "built")
            self.assertTrue(page.is_disabled("#onlineRun"))
            browser.close()
