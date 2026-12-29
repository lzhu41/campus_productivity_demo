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


def service(ident, roles, device, state="online", model="BAAI/bge", precision="INT8", choice=None, **extra):
    return dict(dict(id=ident, name=ident, device=device, choice=choice or device, model=model,
                     precision=precision, framework="OVMS", roles=list(roles), node="P1", state=state,
                     managed=True, warmed=False, busy=False, reason="", url=""), **extra)


def session_for(services, models, **extra):
    """A session whose steps in `models` are served by the services; the rest are fixed tools."""
    profiles = profile("demo", {})
    options = {}
    for role in ("asr", *llm_roles, "query_embedding", "rerank", "det", "rec", "doc"):
        own = [s for s in services if role in s["roles"]] if role in models else []
        options[role] = {s["choice"]: dict(device=s["device"], model=True, state="ready", profile=[
            s["model"], s["precision"], "-", 1, "OVMS", s["device"]]) for s in own} or {
            "CPU": dict(device="CPU", profile=profiles[role], model=False, state="ready")}
    return dict(dict(profile=profiles, options=options, inventory={}, token="fixture", limit=4,
                     choices={k: list(v) for k, v in options.items()}, jobs=[], indexes={},
                     index_models={}), **extra)


def in_view(page, selector):
    page.wait_for_function("""s => { const r = document.querySelector(s).getBoundingClientRect();
        return r.bottom > 0 && r.top < innerHeight; }""", arg=selector)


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
            # no table of chain models: a step without a pick takes one of the device boxes
            self.assertEqual(page.locator("#chainConfig").count(), 0)
            self.assertEqual(page.evaluate("route().query_embedding"), "UHD770")
            browser.close()

    def page_for(self, pw, session, services, board, library=False):
        """The page on fixtures; every request is answered here, so none reaches the network."""
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(5000)
        page.route("**/*", lambda r: r.fulfill(status=404, body=""))
        page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
        for name in ("workbench.js", "deployment.js", "load.js", *(["library.js"] if library else [])):
            page.route("**/"+name, (lambda path: lambda r: r.fulfill(path=path))(name))
        if not library:
            page.route("**/library.js", lambda r: r.fulfill(content_type="text/javascript", body=""))
        page.route("**/session", lambda r: r.fulfill(json=session))
        page.route("**/topology", lambda r: r.fulfill(json=dict(total=4, p=4, e=0, cores=[])))
        page.route("**/services", lambda r: r.fulfill(json=dict(
            services=services, observed_at=1700000000000, operator=False)))

        def on_board(r):
            if r.request.method == "POST":
                data = r.request.post_data_json
                if data.get("action") == "add":
                    board["list"].append(data["id"])
                elif data.get("action") == "remove":
                    board["list"].remove(data["id"])
            r.fulfill(json=board)

        page.route("**/board", on_board)
        return browser, page

    def open(self, pw, session, services, board=None, library=False):
        board = board if board is not None else [s["id"] for s in services]
        browser, page = self.page_for(pw, session, services, dict(list=board, active=None, combos=[]), library)
        previews = []

        def preview(r):
            previews.append(r.request.post_data_json)
            r.fulfill(json=dict(services=[], unsupported=[]))

        page.route("**/preview", preview)
        return browser, page, previews

    def refresh(self, page):
        page.evaluate("refreshServices()")

    def pick(self, page, card, value):
        page.click(card)
        page.select_option("#nodeModel", value)
        page.keyboard.press("Escape")

    def options(self, page):
        return page.locator("#nodeModel option").evaluate_all("o => o.map(x => x.value)")

    def library(self, page, pipeline="light"):
        """Answers 03 and returns what it was asked to do."""
        data = dict(libraries=[dict(name="lib", pipeline=pipeline, files=1, total=1, chunks=1, images=1,
                                    complete=True, updated=1700000000000, dirs=["sample"])],
                    folders=[dict(id="sample", text=1)], datasets="/d", runs=[], presets=[],
                    job=dict(status="idle"))
        posts = []

        def answer(r):
            if r.request.method == "POST":
                posts.append(r.request.post_data_json)
            r.fulfill(json=data)

        page.route("**/library", answer)
        page.route("**/library/job", lambda r: r.fulfill(json=dict(job=dict(status="idle"))))
        return posts

    def test_a_02_offers_only_the_models_of_the_device_boxes(self):
        services = [service("CPU/rr", ["rerank"], "CPU"), service("UHD770/rr", ["rerank"], "UHD770", "stopped")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, board=["CPU/rr"])
            page.goto("http://fixture/")
            page.wait_for_function("chainService('rerank')?.id === 'CPU/rr'")
            page.click('#online [data-stage="rerank"]')
            self.assertEqual(self.options(page), ["CPU/rr"])
            self.assertIn("OVMS", page.inner_text("#nodeModel"))
            self.assertIn("在线", page.inner_text("#nodeModel"))
            self.assertTrue(page.is_hidden("#toBoard"))
            browser.close()

    def test_b_building_and_asking_pick_their_own_embedding(self):
        services = [service(f"{device}/{role}", [role], device)
                    for role in ("doc", "query_embedding") for device in ("CPU", "UHD770")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["doc", "query_embedding"]), services,
                                         library=True)
            self.library(page)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('query_embedding')")
            self.pick(page, '#offline [data-stage="doc"]', "UHD770/doc")
            self.pick(page, '#online [data-stage="query_embedding"]', "CPU/query_embedding")
            for _ in range(2):  # the picks are kept in this browser
                page.wait_for_function("chainService('query_embedding')?.id === 'CPU/query_embedding'")
                self.assertEqual(page.evaluate("[route().doc, route().query_embedding]"), ["UHD770", "CPU"])
                igpu = page.evaluate("deviceName('UHD770')")
                built = page.locator("#libModels span", has_text="文本向量")
                asked = page.locator("#libSearchModels span", has_text="查询向量")
                built.wait_for()
                self.assertIn(igpu, built.inner_text())
                self.assertIn("CPU", asked.inner_text())
                self.assertEqual([built.get_attribute("class"), asked.get_attribute("class")], ["lib-on"] * 2)
                self.assertEqual(page.locator("#libModels select, #libSearchModels select").count(), 0)
                page.reload()
            browser.close()

    def test_c_a_pick_stays_when_it_stops(self):
        services = [service("CPU/q", ["query_embedding"], "CPU"), service("CPU/rr", ["rerank"], "CPU"),
                    service("UHD770/rr", ["rerank"], "UHD770"), service("B70/llm", llm_roles, "B70", model="Qwen")]
        session = session_for(services, ["query_embedding", "rerank", *llm_roles],
                              indexes={"lib": "Lib"}, index_models={"lib": ["BAAI/bge", "INT8"]})
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session, services)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('rerank')?.id === 'UHD770/rr'")
            self.pick(page, '#online [data-stage="rerank"]', "CPU/rr")
            page.select_option("#index", "lib")
            page.wait_for_selector("#onlineWarm:enabled")
            services[1]["state"] = "stopped"
            self.refresh(page)
            page.wait_for_selector("#onlineWarm:disabled")
            self.assertEqual(page.evaluate("[chainService('rerank').id, route().rerank]"), ["CPU/rr", "CPU"])
            self.assertEqual(page.get_attribute('#online [data-stage="rerank"] .lamp', "data-lamp"), "grey")
            self.assertIn("未启动", page.inner_text('#online [data-stage="rerank"]'))
            self.assertIn("重排", page.inner_text("#onlineNext"))
            browser.close()

    def test_d_a_pick_taken_off_the_device_boxes_moves_on(self):
        services = [service("CPU/rr", ["rerank"], "CPU", "stopped"),
                    service("NPU/rr", ["rerank"], "NPU", "stopped"),
                    service("UHD770/rr", ["rerank"], "UHD770", "stopped")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('rerank')?.id === 'UHD770/rr'")
            self.pick(page, '#online [data-stage="rerank"]', "CPU/rr")
            page.evaluate("changeBoard({action:'remove', id:'CPU/rr'})")
            page.wait_for_function("chainService('rerank')?.id === 'UHD770/rr'")
            self.assertEqual(page.evaluate("route().rerank"), "UHD770")
            self.assertIn("iGPU", page.inner_text('#online [data-stage="rerank"]'))
            browser.close()

    def test_e_a_query_model_of_another_library_can_still_be_picked(self):
        services = [service("UHD770/q", ["query_embedding"], "UHD770"),
                    service("CPU/q", ["query_embedding"], "CPU", model="BAAI/other")]
        session = session_for(services, ["query_embedding"], indexes={"a": "A", "b": "B"},
                              index_models={"a": ["BAAI/bge", "INT8"], "b": ["BAAI/other", "INT8"]})
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session, services)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('query_embedding')?.id === 'UHD770/q'")
            page.select_option("#index", "a")
            page.click('#online [data-stage="query_embedding"]')
            other = page.locator('#nodeModel option[value="CPU/q"]')
            self.assertIn("与当前资料库不匹配", other.text_content())
            self.assertFalse(other.evaluate("o => o.disabled"))
            page.select_option("#nodeModel", "CPU/q")
            self.assertEqual(page.locator("#index option").evaluate_all("o => o.map(x => x.value)"), ["", "b"])
            self.assertEqual(page.input_value("#index"), "")
            browser.close()

    def test_f_a_step_without_a_model_does_not_block_one_that_needs_none(self):
        services = [service("CPU/q", ["query_embedding"], "CPU"), service("CPU/rr", ["rerank"], "CPU"),
                    service("B70/llm", llm_roles, "B70", model="Qwen"),
                    service("CPU/asr", ["asr"], "CPU", "stopped"), service("CPU/doc", ["doc"], "CPU", "stopped")]
        session = session_for(services, ["query_embedding", "rerank", "asr", "doc", *llm_roles],
                              indexes={"lib": "Lib"}, index_models={"lib": ["BAAI/bge", "INT8"]})
        with sync_playwright() as pw:
            browser, page, previews = self.open(pw, session, services, board=["CPU/q", "CPU/rr", "B70/llm"])
            page.goto("http://fixture/")
            page.wait_for_function("chainService('answer')?.id === 'B70/llm'")
            page.select_option("#index", "lib")
            page.wait_for_selector("#onlinePreview:enabled")
            with page.expect_request("**/preview"):
                page.click("#onlinePreview")
            sent = previews[-1]["route"]
            self.assertEqual(set(sent), set(session["options"]))
            self.assertEqual({sent[k] for k in llm_roles}, {"B70"})
            browser.close()

    def test_g_a_multimodal_search_without_a_reranker_is_not_sent(self):
        services = [service("vl_embedding:UHD770", ["vl_embedding"], "UHD770", model="Qwen3-VL-E", pictures=True,
                            choice="e"),
                    service("siglip:CPU", ["siglip"], "CPU", model="siglip2", choice="s"),
                    service("vl_rerank:UHD770", ["vl_rerank"], "UHD770", "stopped", pictures=True, choice="r")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, []), services, library=True,
                                         board=["vl_embedding:UHD770", "siglip:CPU"])
            posts = self.library(page, "multimodal")
            page.goto("http://fixture/")
            page.wait_for_function("chainService('vl_embedding') && document.querySelector('#libSelect').value==='lib'")
            page.fill("#libQuery", "clock")
            page.click("#libSearch")
            page.wait_for_function("document.querySelector('#libError').textContent")
            message = "请在 02 选择多模态向量 / 重排（01 需先部署）"
            self.assertEqual(page.inner_text("#libError"), message)
            page.select_option("#libPipeline", "multimodal")
            self.assertTrue(page.is_disabled("#libBuild"))
            page.evaluate("document.querySelector('#libError').textContent=''; document.querySelector('#libBuild').onclick()")
            self.assertEqual(page.inner_text("#libError"), message)
            self.assertIn("01 未部署", page.inner_text("#libSearchModels"))
            self.assertEqual(posts, [])
            browser.close()

    def test_h_a_multimodal_library_asks_with_the_runtime_models(self):
        services = [service(f"{key}:{device}", [key], device, state, model=f"Qwen3-VL-{key}",
                            choice=f"{key}:{device}", pictures=True)
                    for key, device, state in (("vl_embedding", "UHD770", "online"),
                                               ("vl_rerank", "UHD770", "online"),
                                               ("vl_rerank", "NPU", "stopped"))]
        session = session_for(services, [], indexes={"mm": "Pictures"},
                              index_models={"mm": ["Qwen3-VL-vl_embedding", "INT8"]},
                              index_pipelines={"mm": "multimodal"})
        with sync_playwright() as pw:
            browser, page, previews = self.open(pw, session, services)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('vl_rerank')?.id === 'vl_rerank:UHD770'")
            page.select_option("#index", "mm")
            page.evaluate("syncSteps()")
            # no B70 and no vLLM: the iGPU Runtime models of 01 make the chain ready
            page.wait_for_selector("#onlineWarm:enabled")
            self.assertNotIn("未就绪", page.inner_text("#onlineNext"))
            with page.expect_request("**/preview"):
                page.click("#onlinePreview")
            self.assertEqual(previews[-1]["vl"], {"vllm_vl_embedding": "vl_embedding:UHD770",
                                                  "vllm_vl_rerank": "vl_rerank:UHD770"})
            self.assertEqual(set(previews[-1]["route"]), set(session["options"]))
            # pictures on the NPU are offered with the warning that they are unproven there
            page.click('#online [data-stage="rerank"]')
            self.assertEqual(self.options(page), ["vl_rerank:UHD770", "vl_rerank:NPU"])
            self.assertIn("未验证", page.locator('#nodeModel option[value="vl_rerank:NPU"]').text_content())
            page.keyboard.press("Escape")
            # once the model picked is offline, asking is locked again
            services[0]["state"] = "stopped"
            self.refresh(page)
            page.wait_for_selector("#onlineWarm:disabled")
            self.assertIn("未就绪", page.inner_text("#onlineNext"))
            browser.close()

    def test_i_no_second_place_to_pick_models(self):
        services = [service("CPU/q", ["query_embedding"], "CPU", "stopped")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["query_embedding"]), services, board=[],
                                         library=True)
            self.library(page)
            loaded = []
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=services, observed_at=1700000000000, operator=False)) if loaded else r.fulfill(status=500))
            page.goto("http://fixture/")
            page.wait_for_selector("#online article")
            # nothing is said to be missing before the services are known
            self.assertNotIn("设备框中没有", page.text_content("#flows"))
            self.assertIn("…", page.inner_text('#online [data-stage="query_embedding"]'))
            loaded.append(1)
            self.refresh(page)
            page.wait_for_function("document.querySelector('#online').innerText.includes('01 设备框中没有')")
            self.assertEqual(page.locator("#chainConfig").count(), 0)
            page.click('#online [data-stage="query_embedding"]')
            self.assertTrue(page.is_hidden("#nodeModel"))
            self.assertIn("01 设备框中没有查询向量模型", page.inner_text("#nodeText"))
            page.click("#toBoard")
            in_view(page, "#serviceList")
            shown = page.text_content("body")
            self.assertNotIn("链路模型", shown)
            self.assertNotIn("清单", shown)
            browser.close()

    def test_j_picture_and_multimodal_nodes_open(self):
        services = [service("siglip:CPU", ["siglip"], "CPU", model="siglip2", choice="s"),
                    service("vl_embedding:UHD770", ["vl_embedding"], "UHD770", model="Qwen3-VL-E",
                            pictures=True, choice="e"),
                    service("CPU/det", ["det"], "CPU"), service("CPU/rec", ["rec"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["det", "rec"]), services)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("http://fixture/")
            page.wait_for_function("chainService('image') && chainService('vl_embedding')")
            page.evaluate("buildState.image=chainService('image'); flow(offline)")
            for stage, model in (("image", "siglip2"), ("doc", "Qwen3-VL-E")):
                if stage == "doc":
                    page.evaluate("buildState.vl=chainService('vl_embedding'); flow(offline)")
                page.click(f'#offline [data-stage="{stage}"]')
                self.assertIn(model, page.inner_text("#editorInfo"))
                self.assertIn(model, page.inner_text("#nodeModel"))
                self.assertTrue(page.is_hidden("#nodeSettings"))
                page.keyboard.press("Escape")
            # OCR opens on its detector, picked like any other step
            page.click('#offline [data-stage="ocr"]')
            self.assertEqual(self.options(page), ["CPU/det"])
            self.assertTrue(page.is_visible("#ocrRoles"))
            self.assertEqual(errors, [])
            browser.close()

    def test_k_removing_the_last_model_forgets_the_pick(self):
        services = [service("CPU/rr", ["rerank"], "CPU", "stopped"),
                    service("siglip:CPU", ["siglip"], "CPU", "stopped", model="siglip2", choice="s")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services)
            page.goto("http://fixture/")
            page.wait_for_function("chainService('rerank') && chainService('image')")
            for ident in ("CPU/rr", "siglip:CPU"):
                page.evaluate("id => changeBoard({action:'remove', id})", ident)
            page.wait_for_function("document.querySelector('#online [data-stage=rerank]').innerText.includes('01 设备框中没有')")
            self.assertEqual(page.evaluate("[chainService('rerank'), chainService('image'), draftRoute.rerank ?? null]"),
                             [None, None, None])
            self.assertEqual(page.evaluate("""['rerank' in JSON.parse(localStorage.chainRoute),
                'image' in JSON.parse(localStorage.chainExtra)]"""), [False, False])
            browser.close()

    def ocr_services(self, state="stopped", cards=1, **extra):
        """The OCR services of a machine: five official models, the whole ones and PaddleOCR-VL's."""
        def on_b70(ident, roles, **more):
            return service(ident, roles, "B70", state, **dict(dict(cards=cards, card=0 if cards > 1 else None,
                                                                   model=ident), **dict(extra, **more)))

        std = [on_b70(f"{kind}:B70", [kind]) for kind in
               ("std_doc_ori", "std_unwarp", "std_det", "std_line_ori", "std_rec")]
        return std + [on_b70("ocr_std:B70", ["ocr_std"]), on_b70("B70/vLLM/ocrvl", ["vllm_ocrvl"]),
                      service("ocr_vl:B70", ["ocr_vl"], "B70", state, model="PaddleOCR-VL 1.8"),
                      service("ocr_std:CPU", ["ocr_std"], "CPU", state, model="PP-OCRv5")]

    def actions(self, page):
        sent = []
        page.route("**/service", lambda r: (sent.append(r.request.post_data_json),
                                            r.fulfill(json=dict(message="ok"))))
        return sent

    def boxed(self, page):
        return page.locator("#serviceList [data-endpoint]").evaluate_all("n => n.map(e => e.dataset.endpoint)")

    def row(self, page, ident):
        return page.locator("#serviceList .svcRow", has=page.locator(f'[data-endpoint="{ident}"]'))

    def ocr_dialog(self, page, stage="pipeline"):
        page.click(f'#offline [data-stage="{stage}"]')
        page.wait_for_selector("#ocrPickBox:visible")

    def test_split_a_ocr_is_deployed_in_the_device_boxes(self):
        services = self.ocr_services() + [service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, board=["CPU/rr"],
                                         library=True)
            self.library(page)
            sent = self.actions(page)
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceList select.svcAdd:not([hidden])")
            self.assertEqual(page.locator(".ocrConfig, #ocrConfig, #ocrRows, #ocrStartAll").count(), 0)
            add = page.locator("#serviceList .hw", has_text="B70").locator("select.svcAdd")
            names = add.locator("option").all_inner_texts()
            self.assertTrue(any(n.startswith("OCR · 整条 · ocr_std:B70") for n in names))
            self.assertTrue(any(n.startswith("OCR · std_det:B70") for n in names))
            self.assertTrue(any(n.startswith("OCR · PaddleOCR-VL 识别模型") for n in names))
            for ident in ("ocr_std:B70", "std_det:B70", "B70/vLLM/ocrvl"):
                add.select_option(ident)
                self.row(page, ident).wait_for()
            self.row(page, "std_det:B70").locator(".svcAct").click()
            page.wait_for_function("!working")
            self.assertEqual([(a["id"], a["action"]) for a in sent], [("std_det:B70", "start")])
            services[2].update(state="online")
            self.refresh(page)
            sent.clear()
            page.evaluate("window.confirm = () => true")
            self.row(page, "std_det:B70").locator(".svcAct").click()
            page.wait_for_function("!working")
            self.assertEqual([(a["id"], a["action"]) for a in sent], [("std_det:B70", "stop")])
            browser.close()

    def test_split_b_c_k_cards_are_picked_in_the_device_boxes(self):
        services = self.ocr_services(cards=2) + [
            service("B70/rr", ["rerank"], "B70", "stopped", cards=2, card=0),
            service("CPU/rr", ["rerank"], "CPU", "stopped")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=True,
                                         board=["std_det:B70", "std_rec:B70", "B70/vLLM/ocrvl", "ocr_vl:B70",
                                                "B70/rr", "CPU/rr"])
            self.library(page)
            sent = self.actions(page)
            # picks saved before: one card for all of OCR, then one per OCR model
            page.add_init_script("""if(!sessionStorage.seeded){sessionStorage.seeded=1;
                localStorage.ocrCards=JSON.stringify({'std_det:B70':1,'std_rec:B70':-1,'B70/rr':0.5});
                localStorage.ocrBoardMigrated='1'}""")
            page.goto("http://fixture/")
            pick = lambda ident: self.row(page, ident).locator("select[data-card]")
            pick("std_det:B70").wait_for()
            self.assertEqual(page.evaluate("[localStorage.ocrCards??null, JSON.parse(localStorage.serviceCards)['std_det:B70']]"),
                             [None, 1])
            # a saved value that names no card counts as card 0
            self.assertEqual([pick(i).input_value() for i in ("std_det:B70", "std_rec:B70", "B70/rr")],
                             ["1", "0", "0"])
            self.assertEqual(pick("CPU/rr").count(), 0)
            self.assertEqual(pick("B70/rr").locator("option").all_inner_texts(), ["B70 #1", "B70 #2"])
            # c: the VL pipeline has no card of its own, its row picks the recogniser's
            both = 'select[data-card="B70/vLLM/ocrvl"]'
            self.assertEqual(page.locator(both).count(), 2)
            self.assertIn("版面模型在 CPU", pick("ocr_vl:B70").get_attribute("title"))
            pick("ocr_vl:B70").select_option("1")
            self.assertEqual(pick("B70/vLLM/ocrvl").input_value(), "1")
            # k: choosing a card does not select the row
            page.evaluate("endpointId='CPU/rr';serviceView()")
            pick("B70/rr").click()
            pick("B70/rr").select_option("1")
            self.assertEqual(page.evaluate("endpointId"), "CPU/rr")
            # the list stays open and keeps its row through a refresh
            pick("std_rec:B70").focus()
            self.assertTrue(page.evaluate("""async () => {
                const s=document.activeElement; await refreshServices(); return s===document.activeElement}"""))
            self.row(page, "std_det:B70").locator(".svcAct").click()
            page.wait_for_function("!working")
            self.assertEqual([(a["id"], a["settings"]) for a in sent], [("std_det:B70", {"card": 1})])
            # running: the card it is on, and no change
            services[2].update(state="online", card=0)
            self.refresh(page)
            page.wait_for_selector('select[data-card="std_det:B70"]:disabled')
            self.assertEqual(pick("std_det:B70").input_value(), "0")
            services[2].update(state="fault", exited=True, card=0)
            self.refresh(page)
            page.wait_for_selector('select[data-card="std_det:B70"]:enabled')
            self.assertEqual(pick("std_det:B70").input_value(), "1")
            # the column fits a narrow screen
            page.set_viewport_size(dict(width=375, height=900))
            self.assertTrue(page.evaluate(
                "[document.querySelector('#serviceList')].every(e=>e.scrollWidth<=e.clientWidth)"))
            browser.close()

    def test_split_h_the_recogniser_starts_before_its_pipeline(self):
        llm = service("B70/llm", llm_roles, "B70", "stopped", model="Qwen", cards=2, card=0)
        services = [llm, *self.ocr_services(cards=2)]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, llm_roles), services, library=True,
                                         board=["B70/llm", "ocr_vl:B70", "std_det:B70", "B70/vLLM/ocrvl"])
            self.library(page)
            sent = self.actions(page)
            page.goto("http://fixture/")
            page.click("#boards button.primary")
            page.wait_for_function("!startingCombo && !working")
            order = [a["id"] for a in sent]
            self.assertEqual(order[0], "B70/vLLM/ocrvl")
            self.assertEqual(order[-1], "B70/llm")
            self.assertEqual(sorted(order[1:-1]), ["ocr_vl:B70", "std_det:B70"])
            self.assertEqual({a["id"]: a.get("settings") for a in sent}["std_det:B70"], {"card": 0})
            browser.close()

    def test_split_d_f_i_j_ocr_is_picked_in_02_from_the_device_boxes(self):
        services = self.ocr_services() + [service("CPU/doc", ["doc"], "CPU")]
        services[-2]["state"] = "online"  # the only OCR service running is the CPU one
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["doc"]), services, library=True,
                                         board=["CPU/doc", "ocr_std:CPU"])
            posts = self.library(page)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script("localStorage.ocrBoardMigrated='1'")
            page.goto("http://fixture/")
            page.wait_for_selector('#offline [data-stage="pipeline"]')
            page.select_option("#libPipeline", "text")
            page.check("#libFolders input")
            page.wait_for_selector("#libBuild:enabled")
            # j: the card, the split cards and 03's button all open the dialog
            self.ocr_dialog(page)
            self.assertTrue(page.is_hidden("#ocrRoles"))
            self.assertTrue(page.is_hidden("#nodeSettings"))
            devices = page.locator("#libStd option").all_inner_texts()
            self.assertEqual(sum("01 未部署" in d for d in devices), 1)
            self.assertIn("整条 OCR：PP-OCRv5", page.inner_text("#ocrStepList"))
            # d: a device 01 does not hold can be picked; it is shown missing and nothing is built
            page.select_option("#libStd", "B70")
            self.assertIn("01 未部署", page.inner_text("#ocrStepList"))
            page.keyboard.press("Escape")
            self.assertEqual(page.get_attribute('#offline [data-stage="pipeline"] .lamp', "data-lamp"), "red")
            self.assertIn("01 未部署", page.inner_text('#offline [data-stage="pipeline"]'))
            # i: 03 says so and blocks the build
            self.assertIn("OCR 服务：01 未部署", page.inner_text("#libModels"))
            self.assertTrue(page.is_disabled("#libBuild"))
            page.evaluate("document.querySelector('#libBuild').onclick()")
            self.assertIn("01 未部署 OCR 服务", page.inner_text("#libError"))
            self.assertEqual(posts, [])
            page.click("#libOcrEdit")
            page.wait_for_selector("#ocrPickBox:visible")
            page.select_option("#libDeploy", "split")
            self.assertIn("文字检测：01 未部署", page.inner_text("#ocrStepList"))
            page.keyboard.press("Escape")
            self.ocr_dialog(page, "std_det")
            page.keyboard.press("Escape")
            # the pick is kept when 01 gets the services
            for kind in ("std_doc_ori", "std_unwarp", "std_det", "std_line_ori", "std_rec"):
                page.evaluate("id => changeBoard({action:'add', id})", kind+":B70")
            # in the boxes but not running is still not enough
            self.assertTrue(page.is_disabled("#libBuild"))
            for s in services[:5]:
                s["state"] = "online"
            self.refresh(page)
            page.wait_for_selector("#libBuild:enabled")
            self.assertEqual(page.input_value("#libStd"), "B70")
            self.assertIn("B70", page.inner_text('#offline [data-stage="std_det"]'))
            # f: the build sends what 02 shows
            page.click("#libBuild")
            page.wait_for_function("!document.querySelector('#libError').textContent")
            page.wait_for_timeout(200)
            sent = posts[-1]
            self.assertEqual([sent[k] for k in ("action", "impl", "deploy", "std")],
                             ["build", "official", "split", "B70"])
            self.assertEqual(sent["route"]["doc"], "CPU")
            self.assertEqual(errors, [])
            browser.close()

    def test_split_e_det_and_rec_are_picked_from_the_device_boxes(self):
        services = [service(f"{device}/{role}", [role], device) for role in ("det", "rec")
                    for device in ("CPU", "UHD770")] + [service("CPU/doc", ["doc"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["det", "rec", "doc"]), services, library=True,
                                         board=["CPU/det", "CPU/rec", "CPU/doc"])
            posts = self.library(page)
            # nothing is running, so only what the boxes hold is a candidate
            for s in services:
                s["state"] = "stopped"
            page.add_init_script("localStorage.ocrImpl='own';localStorage.ocrDeploy='split';localStorage.ocrBoardMigrated='1'")
            page.goto("http://fixture/")
            page.wait_for_function("chainService('det')?.id === 'CPU/det'")
            page.click('#offline [data-stage="ocr"]')
            self.assertEqual(self.options(page), ["CPU/det"])
            page.keyboard.press("Escape")
            self.assertIn("文字检测", page.inner_text("#libModels"))
            page.evaluate("changeBoard({action:'remove', id:'CPU/det'})")
            page.wait_for_function("!chainService('det')")
            self.assertIsNone(page.evaluate("draftRoute.det ?? null"))
            self.assertNotIn("det", page.evaluate("JSON.parse(localStorage.chainRoute)"))
            self.assertIn("01 未部署", page.inner_text("#libModels"))
            self.assertIn("01 设备框中没有", page.inner_text('#offline [data-stage="ocr"]'))
            page.click('#offline [data-stage="ocr"]')
            self.assertTrue(page.is_hidden("#nodeModel"))
            self.assertTrue(page.is_visible("#toBoard"))
            page.keyboard.press("Escape")
            self.assertEqual(posts, [])
            browser.close()

    def test_split_g_running_ocr_services_move_into_the_device_boxes_once(self):
        services = self.ocr_services() + [service("CPU/rr", ["rerank"], "CPU")]
        services[0].update(state="online")
        services[1].update(state="online")
        session = session_for(services, ["rerank"])
        added = []

        def run(board, fail=False, init=None, listed=True):
            with sync_playwright() as pw:
                browser, page, _ = self.open(pw, session, services, board=board)
                added.clear()

                def on_board(r):
                    if r.request.method == "POST":
                        data = r.request.post_data_json
                        added.append(data["id"])
                        if fail:
                            return r.fulfill(status=409, json=dict(error="no"))
                        board.append(data["id"])
                    r.fulfill(json=dict(list=board, active=None, combos=[]))

                page.route("**/board", on_board)
                if not listed:
                    page.route("**/services", lambda r: r.fulfill(status=500))
                if init:
                    page.add_init_script(init)
                page.goto("http://fixture/")
                page.wait_for_selector("#online article")
                page.wait_for_timeout(500)
                done = page.evaluate("localStorage.ocrBoardMigrated ?? null")
                page.evaluate("refreshServices()")
                page.wait_for_timeout(300)
                browser.close()
                return done

        self.assertEqual(run(["CPU/rr"]), "1")
        self.assertEqual(added, ["std_doc_ori:B70", "std_unwarp:B70"])
        self.assertEqual(run(["std_det:B70"]), "1")
        self.assertEqual(added, [])
        self.assertIsNone(run(["CPU/rr"], fail=True))
        self.assertEqual(added, ["std_doc_ori:B70"])
        self.assertIsNone(run(["CPU/rr"], listed=False))
        self.assertEqual(added, [])
        self.assertEqual(run(["CPU/rr"], init="localStorage.ocrBoardMigrated='1'"), "1")
        self.assertEqual(added, [])

    def test_an_exited_container_can_be_started(self):
        def gone(ident, roles, device, **extra):
            return service(ident, roles, device, "fault", exited=True, reason="容器已退出 / Exited (255)", **extra)

        services = [gone("CPU/rr", ["rerank"], "CPU"), gone("std_det:B70", ["std_det"], "B70", cards=2, card=0),
                    service("CPU/broken", ["asr"], "CPU", "fault")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank", "asr"]), services, library=True)
            self.library(page)
            started = []

            def action(r):
                data = r.request.post_data_json
                started.append((data["id"], data["action"]))
                r.fulfill(status=400, json=dict(error="启动失败示例"))

            page.route("**/service", action)
            page.goto("http://fixture/")
            row, ocr = self.row(page, "CPU/rr"), self.row(page, "std_det:B70")
            ocr.wait_for()
            self.assertEqual(row.locator(".svcAct").inner_text(), "启动")
            self.assertEqual(ocr.locator(".svcAct").inner_text(), "启动")
            self.assertEqual(self.row(page, "CPU/broken").locator(".svcAct").inner_text(), "停止")
            # its card can be chosen again, since nothing is running on one
            self.assertTrue(ocr.locator("select[data-card]").is_enabled())
            row.locator(".svcAct").click()
            page.wait_for_function("!working")
            self.assertEqual(started, [("CPU/rr", "start")])
            started.clear()
            page.click("#boards button.primary")
            page.wait_for_function("!startingCombo && !working")
            self.assertEqual(sorted(started), [("CPU/rr", "start"), ("std_det:B70", "start")])
            self.assertIn("启动失败示例", row.inner_text())
            self.assertIn("启动失败示例", ocr.inner_text())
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
            picked = lambda: page.locator("#nodeModel option:checked").inner_text()
            self.assertIn("iGPU", picked())
            page.click('[data-role="det"]')
            self.assertIn("CPU", picked())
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
            self.assertIn("未启动", picked())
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
