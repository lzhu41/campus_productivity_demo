"""Optional browser regression: install Playwright and Chromium, or set BROWSER_CHANNEL=msedge."""
import time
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


def serve_chart(page):
    """The built diagram script and its styles, which the page asks for under their version."""
    for name in ("chart.js", "chart.css"):
        page.route(f"**/{name}*", (lambda path: lambda r: r.fulfill(path=path))(name))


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
            serve_chart(page)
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

    def page_for(self, pw, session, services, board, library=False, pipeline="textpdf"):
        """The page on fixtures; every request is answered here, so none reaches the network."""
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(5000)
        # an empty browser would start on the multimodal pipeline, whose OCR is PaddleOCR-VL only
        if library and pipeline:  # None: as a browser that was never here
            page.add_init_script(f"if(!localStorage.libraryPipeline)localStorage.libraryPipeline='{pipeline}'")
        page.route("**/*", lambda r: r.fulfill(status=404, body=""))
        page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
        serve_chart(page)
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

    def open(self, pw, session, services, board=None, library=False, pipeline="textpdf"):
        board = board if board is not None else [s["id"] for s in services]
        browser, page = self.page_for(pw, session, services, dict(list=board, active=None, combos=[]), library,
                                      pipeline)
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

    def library(self, page, pipeline="textpdf"):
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

    def test_late_answers_of_a_build_do_not_take_the_page_back(self):
        services = [service("CPU/doc", ["doc"], "CPU"), service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["doc", "rerank"]), services, library=True)

            def job(seq, status, done=0, ident="a", boot="one", **more):
                return dict(seq=seq, status=status, done=done, total=9, id=ident, boot=boot, name=ident, **more)

            def listed(version, *names, state="ready"):
                rows = [dict(name=name, pipeline="textpdf", files=1, total=1, chunks=1, images=0, complete=True,
                             updated=1700000000000, dirs=["sample"], state=state) for name in names]
                return dict(libraries=rows, folders=[dict(id="sample", text=1)], datasets="/d", runs=[],
                            presets=[], list_ver=version, boot=now["job"]["boot"], job=now["job"])
            now = dict(job=job(1, "running", 1))
            now["list"] = listed(1, "half", state="unpublished")
            polls, synced, posted = [], [], []

            def answer(r):
                if r.request.method == "POST":
                    posted.append(r.request.post_data_json)
                    return r.fulfill(json=dict(job=now["job"]))
                r.fulfill(json=dict(now["list"], job=now["job"]))

            def polled(r):
                polls.append(1)
                r.fulfill(json=dict(job=now["job"]))

            def session(r):
                if r.request.method == "POST":
                    synced.append(1)
                r.fallback()
            page.route("**/library", answer)
            page.route("**/library/job", polled)
            page.route("**/session", session)
            page.goto("http://fixture/")
            state = lambda: page.text_content("#libState")
            shows = lambda words: page.wait_for_function(
                "w => (document.querySelector('#libState').textContent+document.querySelector('#libSummary')"
                ".textContent).includes(w)", arg=words, timeout=15000)

            def settle():
                seen = len(polls)
                while len(polls) < seen+2:
                    page.wait_for_timeout(200)
            shows("文件 1 / 9")
            self.assertIn("（未发布，可续建）", page.text_content("#libSelect"))
            self.assertTrue(page.is_disabled("#libSearch"))
            page.click("#libCancel")
            page.wait_for_timeout(200)
            self.assertEqual(posted[-1], dict(action="cancel", job_id="a"))
            now["job"] = job(3, "running", 3)
            shows("文件 3 / 9")
            now["job"] = job(2, "running", 2)
            settle()
            self.assertIn("文件 3 / 9", page.text_content("#libSummary"))
            now["job"] = job(4, "committing", 9)
            shows("正在发布")
            self.assertTrue(page.is_hidden("#libCancel"))
            before = len(synced)
            now["list"] = listed(3, "a")
            now["job"] = job(6, "done", 9, published=True)
            shows("建库完成")
            page.wait_for_function("document.querySelector('#libSelect').value === 'a'")
            now["job"] = job(5, "running", 5)  # answered before the build ended, arriving after
            settle()
            self.assertIn("建库完成", state())
            self.assertEqual(len(synced), before+1)
            now["list"] = listed(2, "old")  # an older list
            page.eval_on_selector("#libReload", "e => e.click()")
            page.wait_for_timeout(500)
            self.assertNotIn("old", page.text_content("#libSelect"))
            # a short build that was never seen running is wrapped up too, and publishes nothing here
            now["list"] = listed(4, "a", "b", state="pending")
            now["job"] = job(8, "stopped", ident="b", published=False, hint="已取消，旧版仍可检索")
            shows("旧版仍可检索")
            page.wait_for_function("document.querySelector('#libSelect').textContent.includes('有未完成的重建')")
            self.assertEqual(len(synced), before+1)
            # a restarted server numbers from the start again
            now["job"] = job(1, "running", 7, ident="c", boot="two")
            shows("c · 建库中")
            # what the instance before answered, arriving now: a poll and a whole list
            now["job"] = job(99, "done", 9, ident="old", published=True)
            now["list"] = dict(listed(99, "gone"), boot="one")
            before = len(synced)
            settle()
            page.eval_on_selector("#libReload", "e => e.click()")
            page.wait_for_timeout(500)
            self.assertIn("c · 建库中", state())
            self.assertNotIn("gone", page.text_content("#libSelect"))
            self.assertEqual(len(synced), before)
            browser.close()

    def test_b_a_configuration_shows_the_time_of_what_it_actually_ran_on(self):
        services = [service(f"{device}/{role}", [role], device)
                    for role in ("det", "rec", "doc") for device in ("CPU", "UHD770")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["det", "rec", "doc"]), services, library=True)
            data = dict(libraries=[], folders=[dict(id="sample", text=1, pdf=1)], datasets="/d",
                        runs=[], presets=[], job=dict(status="idle"))
            saved = []

            def answer(r):
                if r.request.method == "POST":
                    saved.append(r.request.post_data_json["config"])
                    data["presets"] = [dict(saved[0], name="now")]
                r.fulfill(json=data)

            page.route("**/library", answer)
            page.route("**/library/job", lambda r: r.fulfill(json=dict(job=dict(status="idle"))))
            page.on("dialog", lambda dialog: dialog.accept("now"))
            page.add_init_script("localStorage.ocrImpl='own';localStorage.ocrDeploy='split'")
            page.goto("http://fixture/")
            page.wait_for_function("chainService('doc')")
            page.wait_for_selector("#libFolders input", state="attached")
            page.eval_on_selector("#libSavePreset", "e => e.click()")
            page.wait_for_selector("#libChips small", state="attached")
            now = saved[0]
            self.assertEqual({ident.split("/")[1] for ident, _, _ in now["services"]}, {"det", "rec", "doc"})
            run = lambda ts, seconds, config, chunks=3: dict(
                ts=ts, status="done", reused=0, chunks=chunks, images=0, seconds=seconds, files=1, dirs=["sample"],
                config=config, name="r", models={}, stages=[])
            moved = [[ident, device, 1] for ident, device, _ in now["services"]]
            old = {k: v for k, v in now.items() if k != "services"}
            # newest first: one that indexed nothing, one on another card, one that does not say, the one to show
            data["runs"] = [run(4, 1, now, 0), run(3, 2, dict(now, services=moved)), run(2, 3, old), run(1, 4, now)]
            page.reload()
            page.wait_for_function("document.querySelector('#libChips small')?.textContent.startsWith('4.0 s')")
            browser.close()
    def test_b_the_first_visit_picks_a_pipeline_the_machine_can_run(self):
        plain = [service(f"CPU/{role}", [role], "CPU") for role in ("det", "rec", "doc")]
        able = plain+[service("B70/vl", ["vllm_vl_embedding", "vl_embedding"], "B70", pictures=True),
                      service("B70/rank", ["vl_rerank"], "B70", pictures=True)]
        with sync_playwright() as pw:
            # only a first visit is steered; a stored choice stays, and no option is ever disabled
            for services, stored, shown in ((able, None, "multimodal"), (plain, None, "textpdf"),
                                            (plain, "multimodal", "multimodal"),
                                            (able, "light", "textpdf"), (able, "text", "textpdf")):
                with self.subTest(vl=services is able, stored=stored):
                    browser, page, _ = self.open(pw, session_for(services, ["det", "rec", "doc"]), services,
                                                 library=True, pipeline=stored)
                    self.library(page)
                    page.goto("http://fixture/")
                    page.wait_for_function(f"document.querySelector('#libPipeline').value==='{shown}'")
                    page.wait_for_selector('#serviceList [data-endpoint]', state="attached")
                    self.assertEqual(page.input_value("#libPipeline"), shown)
                    self.assertFalse(page.is_disabled('#libPipeline option[value="multimodal"]'))
                    self.assertEqual(page.input_value("#libImpl"), "vl" if shown == "multimodal" else "official")
                    if services is plain:
                        page.select_option("#libPipeline", "multimodal")
                        self.assertEqual(page.input_value("#libPipeline"), "multimodal")
                        self.assertIn("多模态向量：01 未部署", page.inner_text("#libModels"))
                    browser.close()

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

    def test_f_vllm_is_the_large_model_picked_before_b_line(self):
        def llm_service(ident, choice, state):
            return service(ident, llm_roles, "B70", state, model=ident, choice=choice)

        def open_page(pw, vllm, bline):
            services = [llm_service("B70/B-Line", "B70/B-Line", bline), llm_service("B70/vLLM", "B70", vllm)]
            browser, page = self.page_for(pw, session_for(services, llm_roles), services,
                                          dict(list=["B70/B-Line", "B70/vLLM"], active=None, combos=[]))
            page.goto("http://fixture/")
            page.wait_for_function("chainService('answer')")
            return browser, page, services

        def picked(page):
            ids = page.evaluate("['plan','terms','answer'].map(k=>endpointFor(k,draftRoute[k]).id)")
            self.assertEqual(len(set(ids)), 1, ids)
            return ids[0]

        def states(page, services, vllm, bline):
            services[0]["state"], services[1]["state"] = bline, vllm
            page.evaluate("refreshServices()")

        with sync_playwright() as pw:
            for vllm, bline, expected in (("stopped", "stopped", "B70/vLLM"), ("online", "online", "B70/vLLM"),
                                          ("stopped", "fault", "B70/vLLM"), ("fault", "stopped", "B70/vLLM"),
                                          ("stopped", "online", "B70/B-Line"), ("loading", "online", "B70/B-Line"),
                                          ("stopped", "loading", "B70/B-Line"), ("loading", "loading", "B70/vLLM")):
                browser, page, _ = open_page(pw, vllm, bline)
                self.assertEqual(picked(page), expected, (vllm, bline))
                browser.close()
            # an automatic fallback to B-Line is not kept, with or without a reload
            browser, page, services = open_page(pw, "stopped", "online")
            self.assertEqual(picked(page), "B70/B-Line")
            states(page, services, "online", "stopped")
            self.assertEqual(picked(page), "B70/vLLM")
            states(page, services, "stopped", "online")
            self.assertEqual(picked(page), "B70/B-Line")
            services[0]["state"], services[1]["state"] = "stopped", "online"
            page.reload()
            page.wait_for_function("chainService('answer')?.id === 'B70/vLLM'")
            self.assertEqual(picked(page), "B70/vLLM")
            # loading gives way to online, and takes over once it is online itself
            states(page, services, "loading", "online")
            self.assertEqual(picked(page), "B70/B-Line")
            states(page, services, "online", "online")
            self.assertEqual(picked(page), "B70/vLLM")
            browser.close()
            # picked in 02's drawer, B-Line stays; what an earlier page stored does not count as picked
            browser, page, services = open_page(pw, "online", "stopped")
            page.evaluate("localStorage.chainRoute=JSON.stringify({plan:'B70/B-Line',terms:'B70/B-Line',"
                          "answer:'B70/B-Line'})")
            page.reload()
            page.wait_for_function("chainService('answer')?.id === 'B70/vLLM'")
            page.click('#online [data-stage="answer"]')
            page.select_option("#nodeModel", "B70/B-Line")
            page.reload()
            page.wait_for_function("chainService('answer')?.id === 'B70/B-Line'")
            states(page, services, "online", "stopped")
            self.assertEqual(picked(page), "B70/B-Line")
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
            self.assertIn("01 未部署", page.inner_text("#libSearchModels"))
            self.assertEqual(posts, [])
            # a build only embeds: the reranker that is not there does not hold it up
            page.evaluate("document.querySelector('#libError').textContent=''; document.querySelector('#libBuild').onclick()")
            page.wait_for_timeout(500)
            self.assertEqual([(p["action"], p["vl"]) for p in posts],
                             [("build", {"vllm_vl_embedding": "vl_embedding:UHD770"})])
            browser.close()

    def test_g_a_search_answered_after_another_library_was_picked_is_dropped(self):
        services = [service("CPU/q", ["query_embedding"], "CPU"), service("CPU/rr", ["rerank"], "CPU")]
        rows = [dict(name=name, pipeline="textpdf", files=1, total=1, chunks=1, images=0, complete=True,
                     updated=1700000000000, dirs=["sample"]) for name in ("aaa", "bbb")]
        data = dict(libraries=rows, folders=[dict(id="sample", text=1)], datasets="/d", runs=[], presets=[],
                    job=dict(status="idle"))
        held = []
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["query_embedding", "rerank"]), services,
                                         library=True)
            page.route("**/library", lambda r: held.append(r) if r.request.method == "POST"
                       else r.fulfill(json=data))
            page.route("**/library/job", lambda r: r.fulfill(json=dict(job=dict(status="idle"))))
            asked = []
            page.on("request", lambda r: asked.append(r.url) if "/library/thumb" in r.url else None)
            page.goto("http://fixture/")
            page.wait_for_function("document.querySelector('#libSelect').value==='aaa' && chainService('rerank')")

            def ask():
                page.fill("#libQuery", "clock")
                page.click("#libSearch")
                page.wait_for_timeout(300)
                return held[-1]

            def reply(route, words):
                route.fulfill(json=dict(notes=[], ms={}, gen="g1", images=[dict(file=words, thumb="t", score=1,
                                                                                page=1, origin="file")], text=[]))
                page.wait_for_timeout(500)
            first = ask()
            page.select_option("#libSelect", "bbb")
            reply(first, "from-aaa")
            self.assertNotIn("from-aaa", page.inner_html("#libImages"))
            self.assertNotIn("检索中", page.text_content("#libNote"))
            reply(ask(), "from-bbb")
            self.assertEqual(asked, ["http://fixture/library/thumb?name=bbb&gen=g1&id=t"])
            # away and back while a search is under way: its answer belongs to the earlier visit
            first = ask()
            page.select_option("#libSelect", "aaa")
            page.select_option("#libSelect", "bbb")
            reply(first, "stale-bbb")
            self.assertEqual(page.inner_text("#libImages"), "")
            # a build that ends elsewhere selects its library: the results on show go with the old one
            page.select_option("#libSelect", "aaa")
            reply(ask(), "from-aaa")
            self.assertIn("from-aaa", page.inner_text("#libImages"))
            data["job"] = dict(status="done", name="bbb", id="j")
            page.eval_on_selector("#libReload", "e => e.click()")
            page.wait_for_function("document.querySelector('#libSelect').value==='bbb'")
            self.assertEqual(page.inner_text("#libImages"), "")
            browser.close()

    def test_h_online_lists_the_models_the_question_calls(self):
        services = [service("B70/vLLM", llm_roles, "B70", model="big-llm"),
                    service("CPU/q", ["query_embedding"], "CPU", model="text-embed"),
                    service("CPU/rr", ["rerank"], "CPU", model="text-rank"),
                    service("CPU/asr", ["asr"], "CPU", model="whisper"),
                    service("vle:CPU", ["vl_embedding"], "CPU", model="vl-embed", pictures=True, choice="e"),
                    service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", model="vl-rank", pictures=True, choice="r")]
        session = session_for(services, [*llm_roles, "query_embedding", "rerank", "asr"],
                              indexes={"txt": "Text", "mm": "Pictures"},
                              index_models={"txt": ["text-embed", "INT8"], "mm": ["vl-embed", "INT8"]},
                              index_pipelines={"txt": "textpdf", "mm": "multimodal"})
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session, services, library=True)
            self.library(page, "multimodal")
            page.goto("http://fixture/")
            page.wait_for_function("document.querySelectorAll('#onlineModels span').length")

            def listed():
                return [(line.split("：")[0], line.split("：")[1].split(" · ")[0], "未启动" in line)
                        for line in page.locator("#onlineModels span").all_inner_texts()]
            page.select_option("#index", "txt")
            text = [("大模型", "big-llm", False), ("查询向量", "text-embed", False), ("重排", "text-rank", False)]
            self.assertEqual(listed(), text)
            page.select_option("#onlineMode", "audio")
            self.assertEqual(listed(), [("语音识别", "whisper", False), *text])
            page.select_option("#onlineMode", "text")
            page.select_option("#index", "mm")
            self.assertEqual(listed(), [("大模型", "big-llm", False), ("多模态向量", "vl-embed", False),
                                        ("多模态重排", "vl-rank", True)])
            # the state is the one 01 shows, on 03's build and search lists as on 04's
            page.select_option("#libPipeline", "multimodal")
            for state, word, mark in (("loading", "加载中", "lib-loading"), ("fault", "故障", "lib-fault"),
                                      ("stopped", "未启动", "lib-off"), ("online", "在线", "lib-on")):
                services[-2]["state"] = services[-1]["state"] = state
                page.evaluate("refreshServices()")
                page.wait_for_function("w => document.querySelector('#onlineModels').innerText.includes(w)",
                                       arg=f"vl-embed · INT8 · CPU（{word}）")
                for box, name in (("#onlineModels", "vl-rank"), ("#libModels", "vl-embed"),
                                  ("#libSearchModels", "vl-embed")):
                    row = page.locator(f"{box} span", has_text=name)
                    self.assertTrue(row.inner_text().endswith(f"（{word}）"), (box, state, row.inner_text()))
                    self.assertEqual(row.get_attribute("class"), mark, (box, state))
            self.assertEqual(page.locator("#onlineModels :is(select,button,input)").count(), 0)
            self.assertEqual(page.locator("#onlineModels .lib-on").count(), 3)
            # a refresh that fails leaves no state standing as the current one, on 03 as on 04
            page.route("**/services", lambda r: r.fulfill(status=500))
            page.evaluate("refreshServices()")
            page.wait_for_function("document.querySelector('#onlineModels').innerText.includes('状态过期')")
            for box in ("#onlineModels", "#libModels", "#libSearchModels"):
                row = page.locator(f"{box} span", has_text="vl-embed")
                self.assertTrue(row.inner_text().endswith("vl-embed · INT8 · CPU（状态过期）"), (box, row.inner_text()))
                self.assertEqual(row.get_attribute("class"), "lib-stale", box)
            services[-2]["state"] = "fault"
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=services, observed_at=1700000000000, operator=False)))
            page.evaluate("refreshServices()")
            page.wait_for_function("!document.querySelector('#onlineModels').innerText.includes('状态过期')")
            for box in ("#onlineModels", "#libModels", "#libSearchModels"):
                self.assertTrue(page.locator(f"{box} span", has_text="vl-embed").inner_text().endswith("（故障）"), box)
            # an answer names the services its task ran with, not what the form would call next
            page.select_option("#index", "txt")
            asked = dict(kind="ask", status="done", options=dict(index="txt"), summary={}, rows=[],
                         deployment={s["id"]: s for s in services[:4]})
            page.evaluate("job=>answerView(job,{ok:true,answer:'42',ms:{}})", asked)
            bound = page.locator("#onlineBound span")
            expected = ["语音识别：whisper · INT8 · CPU", "大模型：big-llm · INT8 · B70",
                        "查询向量：text-embed · INT8 · CPU", "重排：text-rank · INT8 · CPU"]
            self.assertEqual(bound.all_inner_texts(), expected)
            services[0]["model"] = "other-llm"
            page.evaluate("refreshServices()")
            page.wait_for_function("document.querySelector('#onlineModels').innerText.includes('other-llm')")
            page.select_option("#index", "mm")
            page.select_option("#onlineMode", "text")
            self.assertEqual(bound.all_inner_texts(), expected)
            self.assertNotIn("语音识别", page.inner_text("#onlineModels"))
            pictures = dict(asked, deployment={s["id"]: s for s in (services[0], *services[-2:])})
            page.evaluate("job=>answerView(job,{ok:true,answer:'42',ms:{}})", pictures)
            self.assertEqual([t.split("：")[0] for t in bound.all_inner_texts()], ["大模型", "多模态向量", "多模态重排"])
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
            # OCR is still picked in 01
            page.click('#offline [data-stage="ocr"]')
            self.assertTrue(page.is_hidden("#nodeModel"))
            self.assertEqual(page.inner_text("#toBoard"), "在 01 修改 / Change in 01")
            page.click("#toBoard")
            in_view(page, "#ocrConfig")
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

    def test_each_ocr_model_on_b70_picks_its_own_card(self):
        def on_b70(ident, roles, **extra):
            return service(ident, roles, "B70", "stopped", **dict(dict(cards=2, card=0), **extra))

        services = [on_b70("B70/det", ["std_det"], model="det"), on_b70("B70/rec", ["std_rec"], model="rec"),
                    on_b70("B70/vLLM/ocrvl", ["vllm_ocrvl"], model="PaddleOCR-VL-1.8-0.9B"),
                    service("ocr_vl:CPU", ["ocr_vl"], "CPU", "stopped", model="PaddleOCR-VL 1.8")]
        services += [service("vl:CPU", ["vl_embedding"], "CPU", "stopped", pictures=True, choice="e"),
                     service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", pictures=True, choice="r")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, []), services, library=True)
            self.library(page)
            started = []
            page.route("**/service", lambda r: (started.append(r.request.post_data_json),
                                                r.fulfill(json=dict(message="ok"))))
            # the one card picked for all of them before is where each model starts off
            page.add_init_script("""if(!sessionStorage.seeded){sessionStorage.seeded=1;
                localStorage.ocrCard='1';localStorage.ocrDeploy='split'}""")
            page.goto("http://fixture/")
            det, rec = 'select[data-card="B70/det"]', 'select[data-card="B70/rec"]'
            page.wait_for_selector(det, state="attached")
            self.assertEqual(page.locator("#libCard").count(), 0)
            self.assertEqual(page.evaluate("[localStorage.ocrCard??null, JSON.parse(localStorage.ocrCards)]"),
                             [None, {"B70/det": 1, "B70/rec": 1, "B70/vLLM/ocrvl": 1}])
            page.evaluate("document.querySelector('#ocrConfig').closest('details')?.setAttribute('open','')")
            self.assertEqual(page.input_value(det), "1")
            # a saved value that names no card counts as card 0
            page.evaluate("localStorage.ocrCards=JSON.stringify({'B70/det':-1,'B70/rec':0.5,'B70/vLLM/ocrvl':1})")
            page.reload()
            page.wait_for_selector(det)
            self.assertEqual([page.input_value(det), page.input_value(rec)], ["0", "0"])
            page.select_option(rec, "1")
            page.select_option(det, "0")
            page.reload()
            page.wait_for_selector(det)
            self.assertEqual([page.input_value(det), page.input_value(rec)], ["0", "1"])
            page.click("#ocrStartAll")
            page.wait_for_function("!startingCombo && !working")
            self.assertEqual({a["id"]: a["settings"]["card"] for a in started},
                             {"B70/det": 0, "B70/rec": 1})
            # the test panel only tests an OCR model: it is started in its row
            page.locator("#ocrRows .ocrRow", has=page.locator(rec)).locator("b").click()
            self.assertTrue(page.is_hidden("#serviceStart"))
            # a running model shows the card it is on, and keeps the pick for the next start
            services[0].update(state="online", card=1)
            self.refresh(page)
            page.wait_for_selector(det+":disabled")
            self.assertEqual(page.input_value(det), "1")
            self.assertIn("B70 #2 上运行", page.get_attribute(det, "title"))
            services[0].update(state="stopped", card=0)
            self.refresh(page)
            page.wait_for_selector(det+":enabled")
            self.assertEqual(page.input_value(det), "0")
            # the official VL pipeline has two rows: layout on the CPU, the recogniser with its card
            started.clear()
            page.select_option("#libPipeline", "multimodal")
            page.select_option("#libImpl", "vl")
            both = 'select[data-card="B70/vLLM/ocrvl"]'
            page.wait_for_selector(both)
            self.assertEqual(page.locator("#ocrRows .ocrRow:not(.head) b").all_inner_texts(), ["版面分析", "识别模型"])
            self.assertTrue(page.is_disabled("#libDeploy"))
            self.assertEqual(page.input_value("#libDeploy"), "split")
            self.assertTrue(page.is_hidden("#libStdBox"))
            layout = page.locator('#ocrRows .ocrRow[data-step="layout"]')
            self.assertEqual(layout.locator("select").count(), 0)
            self.assertIn("CPU", layout.inner_text())
            page.select_option(both, "1")
            self.assertEqual(page.evaluate("currentOcr()"), dict(impl="vl", deploy="split", steps=dict(
                layout=dict(device="CPU"), vlrec=dict(device="B70", card=1))))
            page.click("#ocrStartAll")
            page.wait_for_function("!startingCombo && !working")
            self.assertEqual([(a["id"], a.get("settings")) for a in started],
                             [("B70/vLLM/ocrvl", {"card": 1}), ("ocr_vl:CPU", None)])
            # 02 has a card for each of the two, leading to its row
            self.assertEqual(page.locator("#offline [data-stage=layout], #offline [data-stage=vlrec]").count(), 2)
            page.click("#offline [data-stage=vlrec]")
            self.assertEqual(page.evaluate("document.activeElement.dataset.card"), "B70/vLLM/ocrvl")
            browser.close()

    def test_each_step_of_a_split_pipeline_picks_its_device(self):
        kinds = ["std_doc_ori", "std_unwarp", "std_det", "std_line_ori", "std_rec"]
        services = [service(f"{d}/{k}", [k], d, "stopped", model=k) for d in ("CPU", "UHD770") for k in kinds]
        services += [service("ocr_vl:CPU", ["ocr_vl"], "CPU", "stopped"),
                     service("ocr_vl:UHD770", ["ocr_vl"], "UHD770", "stopped"),
                     service("ocrvl_ov:UHD770", ["ocrvl_ov"], "UHD770", "stopped")]
        services += [service("vl:CPU", ["vl_embedding"], "CPU", "stopped", pictures=True, choice="e"),
                     service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", pictures=True, choice="r")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, []), services, library=True)
            posts = self.library(page)
            page.add_init_script("localStorage.ocrDeploy='split'")
            page.goto("http://fixture/")
            page.wait_for_selector('select[data-field="std_det-device"]', state="attached")
            self.assertEqual(page.locator("#ocrRows select").count(), 5)
            page.evaluate("document.querySelector('#ocrConfig').closest('details')?.setAttribute('open','')")
            page.select_option('select[data-field="std_det-device"]', "CPU")
            steps = page.evaluate("currentOcr().steps")
            self.assertEqual({k: v["device"] for k, v in steps.items()},
                             {k: "CPU" if k == "std_det" else "UHD770" for k in kinds})
            self.assertEqual(page.evaluate("ocrServices().map(s => s.id)"),
                             [("CPU/" if k == "std_det" else "UHD770/") + k for k in kinds])
            # with an integrated GPU the VL pipeline can also be one process there
            page.select_option("#libPipeline", "multimodal")
            page.select_option("#libImpl", "vl")
            self.assertEqual(page.locator("#libDeploy option").evaluate_all("o => o.map(x => x.value)"),
                             ["whole", "split"])
            page.select_option("#libDeploy", "split")
            page.wait_for_selector('#ocrRows .ocrRow[data-step="vlrec"]')
            self.assertEqual(page.evaluate("currentOcr().steps"),
                             dict(layout=dict(device="CPU"), vlrec=dict(device="UHD770")))
            page.select_option("#libDeploy", "whole")
            self.assertEqual(page.locator("#libStd option").evaluate_all("o => o.map(x => x.value)"), ["UHD770"])
            page.select_option("#libImpl", "vlov")
            self.assertEqual(page.input_value("#libDeploy"), "whole")
            self.assertTrue(page.is_disabled("#libDeploy"))
            # configurations saved before each step had its own device
            old = "c => readOcr(c)"
            self.assertEqual(page.evaluate(old, dict(impl="vl", deploy="whole", std="B70")), dict(
                impl="vl", deploy="split", steps=dict(layout=dict(device="CPU"), vlrec=dict(device="B70"))))
            self.assertEqual(page.evaluate(old, dict(impl="official", deploy="split", std="CPU"))["steps"],
                             {k: dict(device="CPU") for k in kinds})
            self.assertEqual(posts, [])
            browser.close()

    def test_device_boxes_show_ocr_but_leave_it_to_the_ocr_setup(self):
        services = [service("CPU/rr", ["rerank"], "CPU", "stopped"),
                    service("B70/vLLM/ocrvl", ["vllm_ocrvl"], "B70", model="PaddleOCR-VL-1.8-0.9B", cards=2, card=1),
                    service("ocr_vl:CPU", ["ocr_vl"], "CPU", "stopped", model="PaddleOCR-VL 1.8"),
                    service("CPU/std_det", ["std_det"], "CPU", "stopped")]
        listed = [s["id"] for s in services]
        services += [service("vl:CPU", ["vl_embedding"], "CPU", "stopped", pictures=True, choice="e"),
                     service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", pictures=True, choice="r")]
        boxed = "nodes=>nodes.map(e=>e.dataset.endpoint).filter(id=>!id.startsWith('vl'))"
        with sync_playwright() as pw:
            # listed or not, a set neither starts nor saves them
            for board in (["CPU/rr"], listed):
                browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, board=board,
                                             library=True)
                self.library(page)
                page.add_init_script("localStorage.ocrDeploy='split'")
                page.goto("http://fixture/")
                page.wait_for_selector("#serviceList .svcRow")
                page.select_option("#libPipeline", "multimodal")
                page.select_option("#libImpl", "vl")
                page.evaluate("detected.gpus=[{name:'Arc Pro B70',count:2,integrated:false}];serviceView()")
                # the running one and those the setup needs; std_det is neither
                self.assertEqual(page.locator("#serviceList [data-endpoint]").evaluate_all(boxed),
                                 ["CPU/rr", "ocr_vl:CPU", "B70/vLLM/ocrvl"])
                second = page.locator("#serviceList .hw", has_text="#2")
                self.assertEqual(second.locator("[data-endpoint]").evaluate_all(boxed), ["B70/vLLM/ocrvl"])
                self.assertEqual(page.evaluate("[...members()]"), ["CPU/rr"])
                self.assertIn("(1)", page.inner_text("#boards button.primary"))
                self.assertEqual(page.evaluate("endpointId"), "CPU/rr")  # though an OCR service runs
                row = page.locator("#serviceList .svcRow", has=page.locator('[data-endpoint="ocr_vl:CPU"]'))
                self.assertEqual(row.locator("button:visible").count(), 1)  # only the one that selects it
                self.assertIn("OCR · 在 OCR 配置中操作", row.inner_text())
                self.assertNotIn("组合外", row.inner_text())
                page.evaluate("endpointId='ocr_vl:CPU';serviceView()")
                for control in ("#serviceStart", "#serviceStop", "#deployment"):
                    self.assertTrue(page.is_hidden(control), control)
                page.evaluate("endpointId='CPU/rr';serviceView()")
                self.assertFalse(page.locator("#serviceStart").evaluate("e => e.hidden"))
                browser.close()

    def test_a_box_status_button_switches_the_ocr_setup_and_can_put_it_back(self):
        kinds = ["std_doc_ori", "std_unwarp", "std_det", "std_line_ori", "std_rec"]
        services = [service(f"{d}/{k}", [k], d, "stopped", model=k) for d in ("CPU", "UHD770") for k in kinds]
        services += [service(f"{d}/{k}", [k], d, model=k, choice=d) for d in ("CPU", "UHD770") for k in ("det", "rec")]
        services += [service("CPU/std_rec2", ["rerank"], "CPU", "stopped"),
                     service("ocr_vl:CPU", ["ocr_vl"], "CPU"),
                     service("B70/vLLM/ocrvl", ["vllm_ocrvl"], "B70", model="PaddleOCR-VL-1.8-0.9B", cards=2, card=1),
                     service("ocr_std:CPU", ["ocr_std"], "CPU")]
        services += [service("vl:CPU", ["vl_embedding"], "CPU", "stopped", pictures=True, choice="e"),
                     service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", pictures=True, choice="r")]
        # std_det runs on the CPU while the setup has it on the iGPU
        next(s for s in services if s["id"] == "CPU/std_det")["state"] = "online"
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["det", "rec", "rerank"]), services,
                                         board=["CPU/std_rec2"], library=True)
            self.library(page)
            posted = []
            page.route("**/service", lambda r: (posted.append(r.request.post_data_json),
                                                r.fulfill(json=dict(message="ok"))))
            page.on("dialog", lambda d: d.accept())
            page.add_init_script("if(!localStorage.seeded){localStorage.seeded=1;localStorage.ocrImpl='own';"
                                 "localStorage.ocrDeploy='split';localStorage.libraryPdf='text'}")
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceList .svcRow")
            page.evaluate("detected.gpus=[{name:'Arc Pro B70',count:2,integrated:false}];"
                          "preset({...draftRoute,det:'UHD770',rec:'UHD770'});serviceView();afterServices()")
            setup = ("[$('#libImpl').value,$('#libDeploy').value,$('#libPdf').value,draftRoute.det,draftRoute.rec,"
                     "[...document.querySelectorAll('#ocrRows select')].map(s=>s.value)]")
            original = page.evaluate(setup)
            banner = page.locator("#ocrJumped")
            status = lambda ident: page.locator(f'#serviceList [data-endpoint="{ident}"]')
            row = lambda ident: page.locator("#serviceList .svcRow", has=page.locator(f'[data-endpoint="{ident}"]'))

            # a box shows OCR rows and neither starts nor stops them
            for ident in ("CPU/det", "CPU/std_det", "ocr_std:CPU", "B70/vLLM/ocrvl"):
                self.assertTrue(row(ident).locator(".svcAct").is_hidden(), ident)
                self.assertIn("在 OCR 配置中操作", row(ident).inner_text())

            # the target is the setup as it is: the row flashes and there is nothing to put back
            status("UHD770/det").click()
            self.assertTrue(banner.is_hidden())
            self.assertEqual(page.get_attribute('#ocrRows [data-step="det"]', "data-flash"), "")
            self.assertEqual(page.evaluate(setup), original)

            status("CPU/std_det").click()
            in_view(page, "#ocrConfig")
            self.assertEqual((page.input_value("#libImpl"), page.input_value("#libDeploy")), ("official", "split"))
            self.assertEqual(page.input_value('select[data-field="std_det-device"]'), "CPU")
            self.assertEqual(page.input_value('select[data-field="std_rec-device"]'), "UHD770")
            self.assertEqual(page.input_value("#libPdf"), "ocr")
            self.assertEqual(page.get_attribute('#ocrRows [data-step="std_det"]', "data-flash"), "")
            self.assertEqual(page.evaluate("localStorage.ocrImpl"), "official")  # saved as by hand
            self.assertIn("已切换到 PP-OCRv5 · PaddleOCR 官方流程", banner.inner_text())
            self.assertIn("（原为 PP-OCRv5 · 本项目流程", banner.inner_text())

            # a second jump, then starting, stopping and linking: the way back stays, to the first setup
            status("CPU/rec").click()
            self.assertEqual(page.input_value("#libImpl"), "own")
            self.assertIn("（原为 PP-OCRv5 · 本项目流程", banner.inner_text())
            page.click("#ocrStopAll")
            page.wait_for_function("!working")
            page.uncheck("#ocrLinked")
            page.locator("#ocrRows .ocrRow button:visible").first.click()
            page.wait_for_function("!working")
            page.check("#ocrLinked")
            self.assertTrue(posted)
            self.assertTrue(banner.is_visible())
            banner.locator("button").click()
            self.assertTrue(banner.is_hidden())
            self.assertEqual(page.evaluate(setup), original)
            self.assertEqual(page.evaluate("[localStorage.ocrImpl,localStorage.ocrDeploy,localStorage.libraryPdf]"),
                             ["own", "split", "text"])

            # a whole pipeline, and this demo's det moved to another device
            status("ocr_std:CPU").click()
            self.assertEqual((page.input_value("#libImpl"), page.input_value("#libDeploy"),
                              page.input_value("#libStd")), ("official", "whole", "CPU"))
            status("CPU/det").click()
            self.assertEqual((page.input_value("#libImpl"), page.input_value("#libDeploy")), ("own", "split"))
            self.assertEqual(page.evaluate("[draftRoute.det,draftRoute.rec]"), ["CPU", "UHD770"])
            self.assertEqual(page.input_value('select[data-field="det-device"]'), "CPU")
            banner.locator("button").click()
            self.assertEqual(page.evaluate(setup), original)

            # any change by hand, a warm-up, a build or a reload ends it
            def jump():
                page.evaluate("$('#libImpl').value='own';$('#libImpl').onchange();$('#libDeploy').value='split';"
                              "$('#libDeploy').onchange();preset({...draftRoute,det:'UHD770'});afterServices()")
                status("CPU/std_det").click()
                self.assertTrue(banner.is_visible())

            for change in (lambda: page.select_option('select[data-field="std_rec-device"]', "CPU"),
                           lambda: page.select_option("#libImpl", "own"),
                           lambda: page.select_option("#libDeploy", "whole"),
                           lambda: page.evaluate("$('#offlineWarm').onclick()"),
                           lambda: page.evaluate("$('#libBuild').onclick()")):
                jump()
                change()
                self.assertTrue(banner.is_hidden())
            jump()
            page.reload()
            page.wait_for_selector("#serviceList .svcRow")
            self.assertTrue(page.is_hidden("#ocrJumped"))

            # the multimodal pipeline has the VL implementations, and the card of the recogniser goes with a jump
            page.evaluate("detected.gpus=[{name:'Arc Pro B70',count:2,integrated:false}];serviceView()")
            page.select_option("#libPipeline", "multimodal")
            page.select_option("#libImpl", "vlov")
            status("B70/vLLM/ocrvl").click()
            self.assertEqual((page.input_value("#libImpl"), page.input_value("#libDeploy")), ("vl", "split"))
            self.assertEqual(page.input_value('select[data-field="vlrec-device"]'), "B70")
            self.assertEqual(page.input_value('select[data-card="B70/vLLM/ocrvl"]'), "1")
            self.assertIn("识别模型 B70 #2", banner.inner_text())
            self.assertNotIn("B70 B70", banner.inner_text())
            banner.locator("button").click()
            self.assertEqual(page.input_value("#libImpl"), "vlov")
            browser.close()

    def test_linked_ocr_services_start_and_stop_together(self):
        services = [service("CPU/std_det", ["std_det"], "CPU"), service("CPU/std_rec", ["std_rec"], "CPU", "stopped"),
                    service("ocr_std:CPU", ["ocr_std"], "CPU", "stopped")]
        buttons = "#ocrRows .ocrRow button:visible"
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, []), services, library=True)
            self.library(page)
            started = []
            page.route("**/service", lambda r: (started.append(r.request.post_data_json["id"]),
                                                r.fulfill(json=dict(message="ok"))))
            page.add_init_script("if(!localStorage.ocrDeploy)localStorage.ocrDeploy='split'")
            page.goto("http://fixture/")
            page.wait_for_selector('#ocrRows .ocrRow[data-step="std_rec"]', state="attached")
            page.evaluate("document.querySelector('#ocrConfig').closest('details')?.setAttribute('open','')")
            self.assertTrue(page.is_checked("#ocrLinked"))
            self.assertEqual(page.locator(buttons).count(), 0)
            page.click("#ocrStartAll")  # only what is not online
            page.wait_for_function("!startingCombo && !working")
            self.assertEqual(started, ["CPU/std_rec"])
            page.uncheck("#ocrLinked")
            self.assertEqual(page.locator(buttons).all_inner_texts(), ["停止", "启动"])
            page.reload()
            page.wait_for_selector(buttons)
            self.assertFalse(page.is_checked("#ocrLinked"))
            page.check("#ocrLinked")
            self.assertEqual(page.locator(buttons).count(), 0)
            page.reload()
            page.wait_for_selector('#ocrRows .ocrRow[data-step="std_rec"]')
            self.assertTrue(page.is_checked("#ocrLinked"))
            self.assertEqual(page.locator(buttons).count(), 0)
            # a whole pipeline has one row, started and stopped there
            page.select_option("#libDeploy", "whole")
            self.assertTrue(page.is_hidden("#ocrLinkBox"))
            self.assertEqual(page.locator(buttons).all_inner_texts(), ["启动"])
            browser.close()

    def test_live_load_fetches_only_new_points_and_survives_a_lost_request(self):
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "true")
        asked, lost = [], [False]

        def samples(r):
            query = r.request.url.partition("?since=")[2]
            asked.append(int(query) if query else None)
            if lost[0]:
                return r.abort()
            now = 1700000000000+len(asked)*1000
            since = asked[-1]
            points = [dict(source="dram", ts=t, read=1, write=1, interval_ms=200)
                      for t in range(1700000000000, now+1, 500) if since is None or t > since]
            # two cards, as on the machine whose panel names each of them
            points += [dict(source=f"GPU{i}", pci=f"0000:0{i}:00.0", ts=now, percent=5) for i in (1, 2)]
            points.append(dict(source="cpu", ts=now, cores=[], P={}, E={}, LPE={}))
            r.fulfill(json=dict(now=now, paused=False, since=since, points=points))

        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for([], []), [])
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            page.route("**/samples*", samples)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("http://fixture/")
            page.wait_for_function("feed.now>=1700000003000")
            self.assertIn("B70 #2", page.text_content("aside"))
            self.assertEqual(errors, [])
            self.assertEqual(asked[:2], [None, 1700000000000])
            # what was kept and what arrived join without a hole or a repeat
            self.assertTrue(page.evaluate("feed.points.filter(p=>p.source==='dram').every((p,i,a)=>!i||p.ts-a[i-1].ts===500)"))
            count = page.evaluate("windowData.points.length")
            lost[0] = True
            page.wait_for_function("performance.now()-feed.at>1500")
            self.assertGreaterEqual(page.evaluate("windowData.points.length"), count)
            self.assertIn("DRAM 总计 2", page.text_content("#numbers"))
            page.wait_for_function("performance.now()-feed.at>5000 && windowData.now-feed.now>3500")
            self.assertIn("DRAM 总计 N/A", page.text_content("#numbers"))
            self.assertGreaterEqual(page.evaluate("windowData.points.length"), count)
            lost[0] = False
            page.wait_for_function("performance.now()-feed.at<900")
            self.assertIn("DRAM 总计 2", page.text_content("#numbers"))
            # the panel folds to a strip that stays folded, gives the page its width and opens with curves
            width = lambda selector: page.locator(selector).bounding_box()["width"]
            open_width, open_main = width("aside"), width("main>div")
            page.click("#loadFold")
            self.assertTrue(page.is_hidden("#plots"))
            self.assertTrue(page.is_hidden("#metricsExport"))
            self.assertLess(width("aside"), 60)
            self.assertGreater(width("main>div"), open_main+open_width-80)
            page.reload()
            page.wait_for_function("typeof feed==='object' && feed.points.length>0")
            self.assertEqual(page.locator("#loadFold").inner_text(), "展开实时负载")
            self.assertTrue(page.is_hidden("#plots"))
            page.click("#loadFold")
            self.assertEqual(page.get_attribute("#loadFold", "aria-expanded"), "true")
            self.assertAlmostEqual(width("aside"), open_width, delta=2)
            self.assertGreater(page.locator("#plots canvas:visible").first.evaluate("c=>c.width"), 100)
            # a fault in drawing is reported as one, not shown as lost signal, and the polling goes on
            page.evaluate("() => { surface = () => { throw Error('drawing broke') } }")
            before = len(asked)
            with page.expect_event("pageerror") as caught:
                pass
            self.assertIn("drawing broke", str(caught.value))
            page.wait_for_timeout(2500)
            self.assertGreater(len(asked), before+1)
            self.assertIn("更新", page.text_content("#sampleClock"))
            self.assertNotIn("断流", page.text_content("#sampleClock"))
            self.assertIn("DRAM 总计 2", page.text_content("#numbers"))
            browser.close()

    def test_the_first_samples_may_take_longer_than_the_ones_after(self):
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "true")
        asked = []

        def samples(r):
            asked.append(r.request.url.partition("?since=")[2])
            if len(asked) == 1:
                time.sleep(5)  # all 30 s over a slow link
            r.fulfill(json=dict(now=1700000000000, paused=False, since=None,
                                points=[dict(source="cpu", ts=1700000000000, cores=[], P={}, E={}, LPE={})]))

        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for([], []), [])
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            page.route("**/samples*", samples)
            page.goto("http://fixture/")
            page.wait_for_function("feed.points.length>0", timeout=20000)
            self.assertEqual(asked[0], "")
            self.assertEqual(len([a for a in asked if not a]), 1)
            self.assertNotIn("断流", page.text_content("#sampleClock"))
            browser.close()

    def test_a_lost_request_is_followed_by_all_30_s_again(self):
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "true")
        asked = []

        def samples(r):
            asked.append(r.request.url.partition("?since=")[2])
            if len(asked) == 2:
                return r.abort()
            if len(asked) == 3:
                time.sleep(5)  # all 30 s over a slow link
            since = int(asked[-1]) if asked[-1] else None
            ts = 1700000000000 + len(asked) * 1000
            r.fulfill(json=dict(now=ts, paused=False, since=since,
                                points=[dict(source="cpu", ts=ts, cores=[], P={}, E={}, LPE={})]))

        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for([], []), [])
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            page.route("**/samples*", samples)
            page.goto("http://fixture/")
            page.wait_for_function("missed")
            self.assertEqual(page.evaluate("feed.points.length"), 1)  # the curve stays meanwhile
            page.wait_for_function("feed.now>=1700000004000", timeout=20000)
            self.assertEqual(asked[:4], ["", "1700000000000", "", "1700000002000"])
            browser.close()

    def test_a_saved_configuration_leaves_the_pdf_handling_of_01_alone(self):
        services = [service("CPU/rr", ["rerank"], "CPU"), service("CPU/det", ["det"], "CPU"),
                    service("CPU/rec", ["rec"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank", "det", "rec"]), services,
                                         library=True)
            self.library(page)
            preset = dict(name="all-ocr", route={}, pipeline="textpdf", pdf="ocr", impl="own", deploy="split",
                          ocr=dict(impl="own", deploy="split", steps={}), chunking="merge", workers=None)
            page.route("**/library", lambda r: r.fallback() if r.request.method == "POST" else r.fulfill(json=dict(
                libraries=[], folders=[], datasets="/d", runs=[], presets=[preset], job=dict(status="idle"))))
            page.add_init_script("localStorage.ocrImpl='own';localStorage.libraryPdf='text'")
            page.goto("http://fixture/")
            page.wait_for_selector("#libChips .lib-chip")
            self.assertEqual(page.input_value("#libPdf"), "text")
            page.click("#libChips .lib-chip button >> nth=0")
            self.assertEqual((page.input_value("#libPdf"), page.evaluate("localStorage.libraryPdf")), ("text", "text"))
            self.assertIn("PDF 处理", page.inner_text("#libPresetNote"))
            browser.close()

    def test_nothing_starts_before_the_last_script_has_run(self):
        services = [service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            for library in (False, True):
                browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=library)
                if library:
                    self.library(page)
                errors, held = [], []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.route("**/load.js", lambda r: held.append(r))
                page.goto("http://fixture/", wait_until="commit")
                page.wait_for_timeout(2000)
                held[0].fulfill(path="load.js")
                page.wait_for_timeout(1500)
                self.assertEqual((errors, page.text_content("#error")), ([], ""))
                page.wait_for_selector("#serviceList .svcRow")
                browser.close()

    def test_pdf_handling_is_set_in_01(self):
        services = [service("CPU/rr", ["rerank"], "CPU")]
        services += [service("vl:CPU", ["vl_embedding"], "CPU", "stopped", pictures=True, choice="e"),
                     service("vlr:CPU", ["vl_rerank"], "CPU", "stopped", pictures=True, choice="r")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=True)
            self.library(page)
            page.goto("http://fixture/")
            page.wait_for_selector("#offline [data-stage=pipeline]")
            self.assertEqual(page.locator("#ocrConfig #libPdf").count(), 1)
            self.assertEqual(page.locator("#library select#libPdf").count(), 0)
            locked = '#libPdf option[value="ocr"]'
            for pipeline, impl, model in (("textpdf", "official", "pypdfium2 渲染 + PP-OCRv5"),
                                          ("multimodal", "vl", "pdftoppm 渲染 + PaddleOCR-VL")):
                page.select_option("#libPipeline", pipeline)
                page.select_option("#libImpl", impl)
                self.assertTrue(page.is_disabled("#libPdf"))
                self.assertIn(model, page.text_content(locked))
                self.assertIn("当前实现每页都做 OCR", page.text_content("#libPdfNote"))
                self.assertNotIn("在 03", page.text_content("#flows"))
            self.assertNotIn("PP-OCRv5", page.text_content(locked))
            page.select_option("#libPipeline", "textpdf")
            page.select_option("#libImpl", "own")
            self.assertTrue(page.is_enabled("#libPdf"))
            page.select_option("#libPdf", "text")
            self.assertNotIn("在 03", page.text_content("#flows"))
            self.assertEqual(page.locator("#offline [data-stage=figures]").count(), 0)  # P2 takes none
            for stage in ("pdftext", "render"):
                card = page.locator(f"#offline [data-stage={stage}]")
                self.assertIn("在 01 选择", card.text_content())
                card.click()
                self.assertEqual(page.evaluate("document.activeElement.id"), "libPdf")
            browser.close()

    def test_qwen_vl_parameters_follow_what_the_service_loads(self):
        services = [service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=True)
            page.goto("http://fixture/")
            text = "s=>paramText({model:'Qwen3-VL-Embedding-2B',roles:[],...s})"
            self.assertEqual(page.evaluate(text, dict(roles=["vl_embedding"], pictures=True)), "参数 2.1B")
            self.assertEqual(page.evaluate(text, dict(roles=["vllm_vl_embedding"])), "参数 2.1B")
            self.assertEqual(page.evaluate(text, dict(roles=["vl_embedding"])), "参数 1.7B（文本部分）")
            browser.close()

    def test_the_diagrams_neither_move_nor_take_the_scrolling(self):
        services = [service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=True)
            self.library(page)
            page.set_viewport_size(dict(width=1200, height=600))
            page.goto("http://fixture/")
            page.wait_for_selector("#offline .react-flow__edge-path", state="attached")
            self.assertEqual(page.locator("#flows .react-flow__attribution").count(), 2)
            for side in ("#offline", "#online"):
                card = page.locator(side+" article").first
                card.scroll_into_view_if_needed()
                box, y = card.bounding_box(), page.evaluate("scrollY")
                page.mouse.move(box["x"]+box["width"]/2, box["y"]+5)
                page.mouse.wheel(0, 120)
                page.wait_for_function("y=>scrollY>y", arg=y)
                card.scroll_into_view_if_needed()
                box = card.bounding_box()
                page.mouse.move(box["x"]+box["width"]/2, box["y"]+5)
                page.mouse.down()
                page.mouse.move(box["x"]+box["width"]/2+60, box["y"]+45, steps=5)
                page.mouse.up()
                page.keyboard.press("Escape")
                after = card.bounding_box()
                self.assertEqual((after["x"], after["width"]), (box["x"], box["width"]), side)
            page.locator("#online [data-stage=rerank]").focus()
            page.keyboard.press("Space")
            page.wait_for_selector("#nodeModel", state="visible")
            browser.close()

    def test_the_build_diagram_forks_by_kind_of_file(self):
        services = [service("CPU/rr", ["rerank"], "CPU"),
                    service("B70/vl", ["vllm_vl_embedding", "vl_embedding"], "B70", pictures=True),
                    service("B70/rank", ["vl_rerank"], "B70", pictures=True)]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services, library=True)
            self.library(page)

            def texts_only(r):
                if r.request.method == "POST":
                    return r.fallback()
                r.fulfill(json=dict(libraries=[], folders=[dict(id="sample", text=1, pdf=0, image=0)],
                                    datasets="/d", runs=[], presets=[], job=dict(status="idle")))

            page.route("**/library", texts_only)
            page.set_viewport_size(dict(width=1600, height=1000))
            page.goto("http://fixture/")
            page.wait_for_selector("#libFolders input")
            self.assertTrue(page.is_checked("#splitView"))
            page.uncheck("#splitView")
            shape = """() => { const found={};
                for(const n of document.querySelectorAll('#offline article[data-branch]'))
                    (found[n.dataset.branch]??=[]).push(n.dataset.stage);
                return found }"""
            # the lines as straight pieces: none may run along another or through a card
            tangles = """() => { const bad=[],flat=[],up=[];let crossings=0;
                const grid=document.querySelector('#offline .wired');
                grid.querySelectorAll('.react-flow__edge-path').forEach((p,edge)=>{
                    const at=p.getScreenCTM(),points=[...p.getAttribute('d').matchAll(/(-?[\\d.]+)[ ,](-?[\\d.]+)/g)]
                        .map(([,x,y])=>new DOMPoint(+x,+y).matrixTransform(at));
                    points.slice(1).forEach((b,i)=>{
                        const a=points[i],dx=Math.abs(a.x-b.x),dy=Math.abs(a.y-b.y);
                        if(dx>.5&&dy>.5)bad.push(['slant',edge,dx,dy]);
                        else if(dx>.5)flat.push([Math.min(a.x,b.x),Math.max(a.x,b.x),a.y,edge]);
                        else if(dy>.5)up.push([a.x,Math.min(a.y,b.y),Math.max(a.y,b.y),edge]);
                    });
                });
                for(const [a,b,y] of flat)for(const [x,c,d] of up)if(a<x-1&&x<b-1&&c<y-1&&y<d-1)crossings++;
                // pieces of two lines that share a stretch keep apart
                for(const [name,list] of [['across',flat.map(([a,b,y,e])=>[y,a,b,e])],['down',up]])
                    for(const [at,a,b,e] of list)for(const [other,c,d,f] of list)
                        if(e<f&&Math.abs(at-other)<6&&Math.min(b,d)-Math.max(a,c)>8)bad.push([name,e,f,at,other]);
                for(const n of grid.querySelectorAll('article,.tag')){
                    const {left,right,top,bottom}=n.getBoundingClientRect(),l=left+1,r=right-1,t=top+1,d=bottom-1;
                    for(const [a,b,y] of flat)if(a<r&&b>l&&y>t&&y<d)bad.push(['through',n.textContent.slice(0,12),a,b,y]);
                    for(const [x,c,e] of up)if(x>l&&x<r&&c<d&&e>t)bad.push(['through',n.textContent.slice(0,12),x,c,e]);
                }
                return [flat.length,bad,crossings] }"""
            # cards of one size, whose rows share their middles
            sizes = lambda: page.eval_on_selector_all(
                "#offline .wired article", "a=>[...new Set(a.map(n=>n.offsetWidth+'x'+n.offsetHeight))]")
            row = lambda: page.eval_on_selector_all(
                "#offline .wired article",  # the middles, those a pixel apart counted once
                "a=>a.map(n=>n.getBoundingClientRect().top+n.offsetHeight/2).sort((x,y)=>x-y).filter((v,i,a)=>!i||v-a[i-1]>2)")

            def clean(crossings=0):
                page.wait_for_selector("#offline .react-flow__edge-path", state="attached")
                page.wait_for_timeout(300)
                pieces, bad, found = page.evaluate(tangles)
                self.assertGreater(pieces, 3)
                self.assertEqual(bad, [])
                self.assertLessEqual(found, crossings)
                self.assertEqual(len(sizes()), 1)

            page.select_option("#libPipeline", "multimodal")
            page.select_option("#libImpl", "vl")
            self.assertEqual(page.evaluate(shape), dict(
                text=["chunk"], pdf=["render", "layout", "vlrec", "chunk", "figures"]))
            self.assertEqual(page.eval_on_selector_all("#offline .tag", "a=>a.map(n=>n.dataset.branch)"),
                             ["text", "image", "pdf"])
            # each model and the index have one node
            for stage in ("parse", "doc", "image", "index"):
                self.assertEqual(page.locator(f"#offline [data-stage={stage}]").count(), 1, stage)
            self.assertEqual(page.locator("#offline [data-stage=pdftext]").count(), 0)
            # parsing comes first, left of the three kinds of file, which stand in one column
            lefts = page.eval_on_selector_all("#offline .tag,#offline [data-stage=parse]", "a=>a.map(n=>n.getBoundingClientRect().left+n.offsetWidth/2)")
            self.assertEqual((len(lefts), lefts[0] < min(lefts[1:]), max(lefts[1:])-min(lefts[1:]) < 2), (4, True, True))
            clean(2)
            # the cropped figures reach both picture models
            self.assertEqual(page.locator('#offline .react-flow__edge[data-id^="pdf/figures>"]').count(), 2)
            # three rows: text with its model, pictures with theirs, PDF below both
            middle = lambda selector: page.eval_on_selector(f"#offline {selector}", "n=>n.getBoundingClientRect().top+n.offsetHeight/2")
            for tag, stage in (("text", "doc"), ("image", "image")):
                self.assertLess(abs(middle(f".tag[data-branch={tag}]")-middle(f"[data-stage={stage}]")), 3, tag)
            self.assertLess(middle("[data-stage=doc]"), middle("[data-stage=image]"))
            self.assertLess(middle("[data-stage=image]"), middle("[data-branch=pdf][data-stage=render]"))
            fits = lambda: page.eval_on_selector("#offline", "e=>e.scrollWidth<=e.clientWidth")
            page.set_viewport_size(dict(width=1920, height=1080))
            self.assertTrue(fits())
            page.set_viewport_size(dict(width=1600, height=1000))
            # no card is stretched over the diagram
            self.assertLess(page.locator("#offline [data-stage=index]").bounding_box()["height"], 250)
            # nothing picked: no branch is called empty yet
            self.assertEqual(page.locator("#offline .empty").count(), 0)
            page.check("#libFolders input")
            self.assertEqual(page.eval_on_selector_all("#offline .tag.empty", "a=>a.map(n=>n.dataset.branch)"),
                             ["image", "pdf"])
            card = lambda selector: page.locator("#offline "+selector).first
            self.assertIn("本次无此类文件", card("[data-branch=pdf][data-stage=render]").inner_text())
            self.assertNotIn("本次无此类文件", card("[data-branch=text][data-stage=chunk]").inner_text())
            clean(2)
            # at work, finished and failed cards look as they do in the online chain
            # The states are set and read in one go: the page reads its own state again every two seconds.
            def after(script, *selectors):
                return page.evaluate("""([script,selectors])=>{eval(script);lamps();return selectors.map(s=>{
                    const n=document.querySelector('#offline '+s),e=n.querySelector('em');
                    return [n.className,e.textContent,n.querySelector('.lamp').dataset.lamp]})}""", [script, selectors])
            got = after("buildState.active=['pdf/chunk','doc'];buildState.ran=['parse','pdf/chunk','doc','text/chunk'];"
                        "buildState.failed=['image']", "[data-branch=pdf][data-stage=chunk]",
                        "[data-branch=text][data-stage=chunk]", "[data-stage=doc]", "[data-stage=image]", "[data-stage=parse]")
            self.assertIn("skipped", got[0][0])  # no such file
            self.assertEqual([g[:2] for g in got[1:]], [["done", "完成 done"], ["running", "运行 running"],
                                                        ["failed", "失败 failed"], ["done", "完成 done"]])
            online = page.evaluate("""() => { buildState.active=['doc'];lamps();flow(online,{recall:{state:'running'}});
                const look=n=>{const s=getComputedStyle(n);return [s.outlineStyle,s.outlineColor,s.backgroundColor,s.color]};
                return [look(document.querySelector('#online .running')),look(document.querySelector('#offline .running'))] }""")
            self.assertEqual(online[0], online[1])
            clear = "buildState.active=[];buildState.ran=[];buildState.failed=[]"
            self.assertEqual(after(clear, "[data-stage=doc]")[0][:2], ["waiting", "建库时执行"])
            # a stage at work lights only in the branch of the file
            got = after("buildState.active=['pdf/chunk']", "[data-branch=pdf][data-stage=chunk]",
                        "[data-branch=text][data-stage=chunk]")
            self.assertEqual((got[0][2], got[1][2] == "green"), ("green", False))

            # a question left open in 04 does not take the diagram from the build; a replayed build does
            got = after("buildState.active=['doc'];current={kind:'chain',status:'done',options:{},route:{},nodes:{}}",
                        "[data-stage=doc]")
            self.assertEqual(got[0][:2], ["running", "运行 running"])
            got = after("buildState.active=[];lamps();current={kind:'build',status:'done',options:{},route:{}};"
                        "buildState.active=['doc']", "[data-stage=doc]")
            self.assertEqual(got[0][0], "waiting")

            # switching between split and merged draws the replayed record as it was, its times included
            replay = """([kind,role,reuse])=>{
                const was=buildState.active; buildState.active=[];
                current=null; current={kind,status:'done',options:{role},route:{},profile:visibleProfile()};
                flow(offline,{parse:{state:'done',ms:5},chunk:{state:'done',ms:7}},reuse);
                const read=()=>[...document.querySelectorAll('#offline [data-stage=parse]')]
                    .map(n=>[n.className.split(' ')[0],n.querySelector('em').textContent]);
                const out=[read()];
                for(let i=0;i<2;i++){document.querySelector('#splitView').click();out.push(read())}
                current=null;flow(offline);buildState.active=was;return out}"""
            for kind, role, reuse, state, said in (("build", None, False, "done", "完成 done 5.0 ms"),
                                                   ("probe", "det", False, "done", "完成 done 5.0 ms"),
                                                   ("build", None, True, "skipped", "跳过 skipped")):
                merged, split, again = page.evaluate(replay, [kind, role, reuse])
                self.assertEqual((merged, again), ([[state, said]], [[state, said]]), (kind, reuse))
                self.assertEqual((len(split), split[0]), (3, [state, said]), (kind, reuse))
            page.evaluate("current=null;buildState.active=[];lamps()")

            # split: one pipeline to a row for each kind of file, kept over a reload
            page.check("#splitView")
            page.wait_for_function("document.querySelectorAll('#offline article[data-stage=parse]').length===3")
            middles = page.eval_on_selector_all("#offline .tag", "a=>a.map(n=>n.getBoundingClientRect().top+n.offsetHeight/2)")
            self.assertEqual((len(middles), middles == sorted(middles)), (3, True))
            for kind, middle_y in zip(("text", "image", "pdf"), middles):
                for stage in ("parse", "index", "save"):
                    box = page.locator(f"#offline [data-branch={kind}][data-stage={stage}]").bounding_box()
                    self.assertLess(abs(box["y"]+box["height"]/2-middle_y), 3, (kind, stage))
            self.assertEqual(page.evaluate(shape)["image"], ["parse", "index", "save", "doc", "image"])
            page.wait_for_timeout(300)
            self.assertEqual([b for b in page.evaluate(tangles)[1] if b[0] in ("slant", "through")], [])
            # the chunking rules are read whole on the half card
            for width in (1920, 1600, 1086, 1024):
                page.set_viewport_size(dict(width=width, height=1000))
                page.wait_for_timeout(300)
                if width==1086:  # the cards are as narrow here as beside the sidebar of a 1600 screen
                    self.assertLess(page.locator("#offline article.mini").first.bounding_box()["width"], 105)
                self.assertEqual(page.eval_on_selector_all(
                    "#offline article.mini[data-stage=chunk] .stageMeta>span",
                    "a=>a.filter(n=>n.scrollHeight>n.clientHeight+1).map(n=>n.textContent)"), [], width)
            page.set_viewport_size(dict(width=1600, height=1000))
            # all three kinds of file: what one kind is at, or failed at, shows in its row alone
            rows = """script=>{const was=buildState.kinds;buildState.kinds={text:true,image:true,pdf:true};
                buildState.active=[];buildState.failed=[];buildState.ran=[];eval(script);flow(offline);
                const out=[...document.querySelectorAll('#offline article')].filter(n=>/^(running|failed|done)/.test(n.className))
                    .map(n=>`${n.dataset.branch}/${n.dataset.stage} ${n.className.split(' ')[0]} ${n.querySelector('.lamp').dataset.lamp}`).sort();
                buildState.kinds=was;buildState.active=[];buildState.failed=[];flow(offline);return out}"""
            self.assertEqual(page.evaluate(rows, "buildState.active=['parse','pdf/parse','doc','pdf/doc'];"
                                                 "buildState.failed=['image','pdf/image']"),
                             ["pdf/doc running green", "pdf/image failed red", "pdf/parse running green"])
            got = page.evaluate(rows, "buildState.active=['doc','image/doc'];buildState.ran=['image','image/image']")
            self.assertEqual([r.rsplit(" ", 1)[0] for r in got], ["image/doc running", "image/image done"])
            # the index and saving are done once for the whole build
            self.assertEqual([r.rsplit(" ", 1)[0] for r in page.evaluate(rows, "buildState.active=['index']")],
                             ["image/index running", "pdf/index running", "text/index running"])
            # a card that was lit reads again as it did before
            self.assertEqual(page.inner_text("#offline [data-branch=text][data-stage=parse] em"), "等待 waiting")
            page.evaluate("buildState.ran=['parse'];lamps();buildState.ran=[];lamps()")
            self.assertEqual(page.inner_text("#offline [data-branch=text][data-stage=parse] em"), "等待 waiting")
            page.reload()
            page.wait_for_selector("#offline article[data-branch=image][data-stage=parse]")
            self.assertTrue(page.is_checked("#splitView"))
            page.uncheck("#splitView")
            page.wait_for_function("document.querySelectorAll('#offline article[data-stage=parse]').length===1")

            page.select_option("#libPipeline", "textpdf")
            page.select_option("#libImpl", "own")
            self.assertEqual(page.evaluate(shape), dict(text=["chunk"], pdf=["pdftext", "render", "pipeline", "chunk"]))
            self.assertEqual(page.locator("#offline [data-stage=doc]").count(), 1)
            clean()
            # too narrow: the diagram scrolls, it does not wrap
            wide = row()
            for width in (1024, 375):
                page.set_viewport_size(dict(width=width, height=900))
                page.wait_for_function("document.documentElement.scrollWidth<=innerWidth")  # laid out again
                self.assertEqual(len(row()), len(wide), width)
                clean()

            page.set_viewport_size(dict(width=1600, height=1000))
            page.select_option("#libPipeline", "plain")
            self.assertEqual(page.evaluate(shape), dict(text=["chunk"]))
            self.assertEqual(len(row()), 1)
            clean()
            browser.close()

    def test_05_lists_the_records_of_builds(self):
        services = [service("CPU/doc", ["doc"], "CPU"), service("CPU/rr", ["rerank"], "CPU")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["doc", "rerank"]), services, library=True)
            self.library(page)
            made = lambda ts, name, status: dict(ts=ts, name=name, status=status, dirs=["sample"], pipeline="plain",
                                                 mode="serial", seconds=2, files=1, failed=0, skipped=0, reused=0,
                                                 chunks=1, images=0, models={}, stages=[])
            runs = [made(1700000000000, "good", "done"), made(1700000100000, "bad", "failed")]
            asked = []

            def listed(r):
                if r.request.method == "POST":
                    asked.append(r.request.post_data_json)
                    runs.pop(0)
                r.fulfill(json=dict(libraries=[], folders=[], datasets="/d", runs=runs, presets=[],
                                    job=dict(status="idle")))

            page.route("**/library", listed)
            page.route("**/load?*", lambda r: r.fulfill(status=404, json=dict(error="没有这条记录的时间信息")))
            page.goto("http://fixture/")
            page.wait_for_function("document.querySelectorAll('#history option').length===3")
            options = page.locator("#history option").all_inner_texts()
            self.assertIn("建库 · 失败", options[1])
            self.assertIn("good", options[2])
            page.evaluate("unfold($('#historyPanel'))")
            page.select_option("#history", "run:1700000000000")
            self.assertEqual(page.locator("#historyTools button").count(), 4)
            self.assertIn("建库 · good", page.inner_text("#loadTitle"))
            with page.expect_download() as got:
                page.click("#export")
            self.assertEqual(got.value.suggested_filename, "build-1700000000000.json")
            page.evaluate("busy(true)")
            self.assertTrue(page.is_disabled("#export"))
            page.evaluate("busy(false)")  # something unrelated ended; the build is still chosen
            with page.expect_download() as again:
                page.click("#export")
            self.assertEqual(again.value.suggested_filename, "build-1700000000000.json")
            page.once("dialog", lambda d: d.accept())
            page.click("#historyTools .run-drop")
            page.wait_for_function("document.querySelectorAll('#history option').length===2")
            self.assertEqual(asked, [dict(action="delete_run", ts=1700000000000)])
            self.assertFalse(page.is_visible("#loadPanel"))
            self.assertTrue(page.is_disabled("#export"))
            browser.close()

    def test_the_pipeline_never_limits_01(self):
        services = [service("CPU/rr", ["rerank"], "CPU"), service("CPU/det", ["det"], "CPU"),
                    service("CPU/rec", ["rec"], "CPU", "stopped"),
                    service("CPU/doc", ["doc"], "CPU"),
                    service("B70/vl", ["vllm_vl_embedding", "vl_embedding"], "B70", pictures=True),
                    service("B70/rank", ["vl_rerank"], "B70", pictures=True)]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank", "det", "rec", "doc"]),
                                         services, board=[], library=True)
            posts = self.library(page)
            record = dict(ts=1700000000000, name="old", status="done", dirs=["sample"], pipeline="light",
                          impl="none", deploy=None, pdf="text", chunking="merge", size=500, overlap=50,
                          mode="serial", workers=None, seconds=2, files=3, failed=0, skipped=0, reused=0,
                          chunks=2, images=1, no_text_pages=2, models=dict(doc="BAAI/bge · INT8 · CPU"),
                          stages=[dict(key="pdftext", unit="页", count=2, ms=5, busy_ms=5)])

            def recorded(r):
                if r.request.method == "POST":
                    return r.fallback()
                r.fulfill(json=dict(libraries=[], folders=[dict(id="sample", text=1, pdf=0)], datasets="/d",
                                    runs=[record], presets=[], job=dict(status="idle")))

            page.route("**/library", recorded)
            page.goto("http://fixture/")
            page.wait_for_selector("#offline [data-stage=pipeline]")
            page.wait_for_selector("#libRuns .run-open", state="attached")
            page.eval_on_selector("#libRuns .run-open", "e => e.click()")
            detail = page.text_content("#libRuns .run-detail")
            for words in ("（旧）", "OCR 实现：不使用 OCR", "只读文字层"):
                self.assertIn(words, detail)
            box = lambda ident: page.locator(f'#serviceList .svcRow:has([data-endpoint="{ident}"])')
            enabled = lambda: [page.is_enabled(f'#libImpl option[value="{i}"]') for i in ("official", "own", "vl", "vlov")]
            page.evaluate("document.querySelector('#offlineKind').value='ocr';syncSteps()")

            page.select_option("#libImpl", "own")
            page.select_option("#libDeploy", "split")
            page.select_option("#libPipeline", "plain")
            self.assertIn("不使用 OCR", page.inner_text("#ocrNote"))
            for shown in ("#libDeployBox", "#libImplBox", "#libPdfBox", "#ocrRows", "#ocrConfig .ocrActs"):
                self.assertTrue(page.is_visible(shown), shown)
            self.assertEqual((page.input_value("#libImpl"), enabled()), ("own", [True]*4))
            self.assertEqual(page.input_value("#offlineKind"), "ocr")
            self.assertTrue(page.is_enabled('#offlineKind option[value="ocr"]'))
            self.assertEqual(page.locator(
                "#offline [data-stage=det], #offline [data-stage=pipeline], #offline [data-stage=render]").count(), 0)
            # the boxes keep what 01's setup needs
            self.assertEqual((box("CPU/det").count(), box("CPU/rec").count()), (1, 1))

            # neither pipeline changes 01's choice; what does not fit is said by 02 and 03
            page.select_option("#libPipeline", "multimodal")
            self.assertEqual((page.input_value("#libImpl"), enabled()), ("own", [True]*4))
            need = "需要 PaddleOCR-VL，01 当前选的是本项目 PP-OCR"
            for where in ("#ocrNote", "#libModels", "#offline [data-stage=ocrNeed]"):
                self.assertIn(need, page.inner_text(where), where)
            card = page.inner_text("#offline [data-stage=ocrNeed]")
            for words in ("文字检测", "（在线）", "文字识别", "（未启动）"):
                self.assertIn(words, card)
            self.assertNotIn("文字检测", page.inner_text("#libModels"))
            page.select_option("#libImpl", "vl")
            self.assertEqual(page.locator("#offline [data-stage=ocrNeed]").count(), 0)
            self.assertNotIn("需要", page.inner_text("#libModels"))
            page.select_option("#libPipeline", "textpdf")
            self.assertEqual(page.input_value("#libImpl"), "vl")
            self.assertIn("需要 PP-OCRv5，01 当前选的是官方 PaddleOCR-VL", page.inner_text("#libModels"))

            page.wait_for_selector("#libFolders input")
            page.check("#libFolders input")
            page.fill("#libName", "plain")
            self.assertTrue(page.is_disabled("#libBuild"))
            self.assertIn("需要 PP-OCRv5", page.get_attribute("#libBuild", "title"))

            # 01 may do without OCR under any pipeline, and nothing of 02 or 03 takes that back
            page.select_option("#libImpl", "none")
            hidden = ("#libDeployBox", "#libPdfBox", "#libStdBox", "#ocrRows", "#ocrConfig .ocrActs")
            offered = lambda: page.eval_on_selector_all("#libImpl option", "a=>a.filter(o=>!o.disabled).length")
            for pipeline, builds in (("multimodal", "PaddleOCR-VL"), ("textpdf", "PP-OCRv5"), ("plain", None)):
                page.select_option("#libPipeline", pipeline)
                self.assertEqual((page.input_value("#libImpl"), offered(), page.is_enabled("#libImpl")), ("none", 5, True))
                for selector in hidden:
                    self.assertFalse(page.is_visible(selector), selector)
                # the boxes ask for no OCR service; one that runs is still listed and can be stopped
                self.assertEqual((box("CPU/det").count(), box("CPU/rec").count()), (1, 0))
                self.assertTrue(box("CPU/det").locator("button[data-action=stop]").is_visible())
                if not builds:
                    page.wait_for_selector("#libBuild:enabled")
                    self.assertEqual(page.locator("#offline [data-stage=ocrNeed]").count(), 0)
                    continue
                need = f"需要 {builds}，01 当前选的是不使用 OCR"
                self.assertTrue(page.is_disabled("#libBuild"))
                self.assertIn(need, page.get_attribute("#libBuild", "title"))
                for split in (True, False):
                    page.set_checked("#splitView", split)
                    card = page.locator("#offline [data-stage=ocrNeed]").first
                    self.assertIn(need, card.inner_text())
                    self.assertEqual(set(page.eval_on_selector_all("#offline [data-stage=ocrNeed] .lamp",
                                                                   "a=>a.map(l=>l.dataset.lamp)")), {"grey"})
                    self.assertEqual(page.locator("#offline article[data-stage=parse]").count() > 1, split)
                    card.click()
                    self.assertEqual(page.evaluate("document.activeElement.id"), "libImpl")
                page.set_checked("#splitView", True)
            page.reload()
            page.wait_for_selector("#libFolders input")
            self.assertEqual(page.input_value("#libImpl"), "none")
            page.select_option("#libImpl", "vl")
            self.assertEqual(page.locator("#library .lib-form a").count(), 0)
            self.assertNotIn("在 01 修改", page.inner_text("#library .lib-form"))
            self.assertTrue(box("CPU/det").locator("button[data-action=stop]").is_hidden())
            page.check("#libFolders input")
            page.fill("#libName", "plain")

            # a status button in the boxes goes to its OCR whatever 02 says, and leaves 02 alone
            page.select_option("#libPipeline", "multimodal")
            page.evaluate("ocrJump(services.find(s=>s.id==='CPU/det'))")
            self.assertEqual((page.input_value("#libImpl"), page.input_value("#libPipeline")), ("own", "multimodal"))
            self.assertTrue(page.is_visible("#ocrJumped"))

            page.select_option("#libPipeline", "plain")
            page.wait_for_selector("#libBuild:enabled")
            page.click("#libBuild")
            page.wait_for_timeout(300)
            build = [p for p in posts if p.get("action") == "build"][-1]
            self.assertEqual((build["pipeline"], build["ocr"], build["pdf"]),
                             ("plain", dict(impl="none", deploy=None, steps={}), "text"))
            self.assertEqual(page.input_value("#libImpl"), "own")
            browser.close()

    def test_official_ocr_status_button_jumps_under_multimodal(self):
        services = [service("CPU/std", ["ocr_std"], "CPU"),
                    service("B70/vl", ["vllm_vl_embedding", "vl_embedding"], "B70", pictures=True),
                    service("B70/rank", ["vl_rerank"], "B70", pictures=True)]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services,
                                         library=True, pipeline="multimodal")
            self.library(page)
            page.goto("http://fixture/")
            page.click('#serviceList [data-endpoint="CPU/std"]')
            page.wait_for_selector("#ocrJumped:not([hidden])")
            self.assertEqual([page.input_value(i) for i in ("#libImpl", "#libDeploy", "#libStd", "#libPipeline")],
                             ["official", "whole", "CPU", "multimodal"])
            self.assertIn("需要 PaddleOCR-VL", page.inner_text("#ocrNote"))
            browser.close()

    def test_no_card_of_a_diagram_is_cut_or_covered(self):
        services = [service("B70/vl", ["vllm_vl_embedding", "vl_embedding"], "B70", pictures=True),
                    service("B70/rank", ["vl_rerank"], "B70", pictures=True),
                    service("UHD770", ["doc", "query_embedding"], "UHD770"), service("CPU/rr", ["rerank"], "CPU")]
        # what is drawn around a card: the outline of a state is 2 px, of the focus 2 px at 2 px off
        faults = """(state) => {
            const bad=[];
            for(const chain of ['#offline','#online']){
                const cards=[...document.querySelector(chain).querySelectorAll('article')];
                const note=document.querySelector(chain+' .react-flow__attribution').getBoundingClientRect();
                for(const card of cards){
                    const was=card.className;
                    if(state==='focus')card.focus({focusVisible:true});else card.classList.add(state);
                    const style=getComputedStyle(card),r=card.getBoundingClientRect(),name=chain+' '+card.dataset.stage;
                    const pad=style.outlineStyle==='none'?0:parseFloat(style.outlineWidth)+Math.max(0,parseFloat(style.outlineOffset));
                    if(!pad&&state!=='done')bad.push(name+' has no outline');
                    for(let box=card.parentElement;box&&box!==document.body;box=box.parentElement){
                        const s=getComputedStyle(box);
                        if(s.overflowX==='visible'&&s.overflowY==='visible')continue;
                        const c=box.getBoundingClientRect(),left=r.left-pad-c.left+box.scrollLeft;
                        if(r.top-pad<c.top-.5||r.bottom+pad>c.bottom+.5||left<-.5||left+r.width+2*pad>box.scrollWidth+.5)
                            bad.push(`${name} cut by ${box.id||box.className}`);
                    }
                    if(r.left-pad<note.right&&r.right+pad>note.left&&r.top-pad<note.bottom&&r.bottom+pad>note.top)
                        bad.push(name+' under the attribution');
                    const text=card.querySelector('em');
                    if(text.getClientRects().length&&text.offsetTop+text.scrollHeight>card.clientHeight+1)
                        bad.push(name+' text over the bottom');
                    card.className=was;card.blur();
                }
                if(!cards.length)bad.push(chain+' empty');
            }
            return bad}"""
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank"]), services,
                                         library=True, pipeline="multimodal")
            self.library(page)
            page.goto("http://fixture/")
            page.wait_for_selector("#offline [data-stage=parse]")
            page.select_option("#libImpl", "vl")
            page.keyboard.press("Tab")
            for width in (1920, 1600, 1314, 1024, 390):
                page.set_viewport_size(dict(width=width, height=1000))
                for split in (True, False):
                    page.set_checked("#splitView", split)
                    page.wait_for_timeout(300)
                    for state in ("running", "done", "failed", "focus"):
                        self.assertEqual(page.evaluate(faults, state), [], (width, split, state))
                    # a replayed record adds the time of each stage to its card
                    over = page.evaluate("""() => {
                        current={kind:'build',status:'done',options:{},route:{},profile:visibleProfile()};
                        flow(offline,Object.fromEntries(offlineSteps.concat('ocr','image').map(k=>[k,{state:'done',ms:123456}])),false);
                        const out=[...document.querySelectorAll('#offline article')].filter(n=>{const e=n.querySelector('em');
                            return e.getClientRects().length&&e.offsetTop+e.scrollHeight>n.clientHeight+1}).map(n=>n.dataset.stage);
                        current=null;flow(offline);return out}""")
                    self.assertEqual(over, [], (width, split, "replayed"))
            browser.close()

    def test_a_stopped_container_can_be_started(self):
        services = [service("CPU/rr", ["rerank"], "CPU", "stopped"),
                    service("std_det:B70", ["std_det"], "B70", "stopped", cards=2, card=0),
                    service("CPU/broken", ["asr"], "CPU", "fault")]
        with sync_playwright() as pw:
            browser, page, _ = self.open(pw, session_for(services, ["rerank", "asr"]), services, library=True)
            self.library(page)
            page.add_init_script("localStorage.ocrDeploy='split';localStorage.ocrLinked='0'")
            started = []

            def action(r):
                data = r.request.post_data_json
                started.append((data["id"], data["action"]))
                r.fulfill(status=400, json=dict(error="启动失败示例"))

            page.route("**/service", action)
            page.goto("http://fixture/")
            row = page.locator("#serviceList .svcRow", has=page.locator('[data-endpoint="CPU/rr"]'))
            ocr = page.locator("#ocrRows .ocrRow[data-state=stopped]")
            ocr.wait_for(state="attached")
            self.assertEqual(row.locator(".svcAct").inner_text(), "启动")
            self.assertEqual(ocr.locator("button").inner_text(), "启动")
            self.assertEqual(page.locator("#serviceList .svcRow", has=page.locator('[data-endpoint="CPU/broken"]'))
                             .locator(".svcAct").inner_text(), "停止")
            # its card can be chosen again, since nothing is running on one
            self.assertTrue(ocr.locator("select[data-card]").is_enabled())
            row.locator(".svcAct").click()
            page.wait_for_function("!working")
            self.assertEqual(started, [("CPU/rr", "start")])
            started.clear()
            page.click("#boards button.primary")
            page.wait_for_function("!startingCombo && !working")
            # a set starts no OCR service; the OCR setup does
            self.assertEqual(started, [("CPU/rr", "start")])
            self.assertIn("启动失败示例", row.inner_text())
            started.clear()
            page.click("#ocrStartAll")
            page.wait_for_function("!startingCombo && !working")
            self.assertEqual(started, [("std_det:B70", "start")])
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
        services.append(service("CPU/rr", ["rerank"], "CPU", managed=False, reason="Shared"))  # the one boxed service
        session = dict(profile=profiles, options=options, inventory={}, limit=4, token="fixture",
                       choices={k: list(v) for k, v in options.items()}, jobs=[], indexes={}, index_models={})
        html = Path("index.html").read_text("utf8").replace("{{mode}}", "external")
        html = html.replace("{{report}}", "false").replace("{{samples}}", "false")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
            page = browser.new_page()
            page.set_default_timeout(4000)
            page.route("http://fixture/", lambda r: r.fulfill(content_type="text/html", body=html))
            serve_chart(page)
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
            page.wait_for_function("document.querySelectorAll('#offline .react-flow__edge').length>=5")
            self.assertEqual(page.locator("#online article").count(), 8)
            for width, columns in ((1440, 6), (1024, 3), (375, 1)):  # without the library card's PDF tools
                page.set_viewport_size(dict(width=width, height=900))
                page.wait_for_function("""n=>new Set([...document.querySelectorAll('#offline article')]
                    .map(e=>Math.round(e.getBoundingClientRect().left))).size===n""", arg=columns)
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
            page.evaluate("preset({det:'CPU',rec:'UHD770'})")  # what the OCR rows of 01 pick
            card.click()
            page.click('[data-role="rec"]')
            self.assertIn("iGPU", page.inner_text("#nodeText"))
            page.click('[data-role="det"]')
            self.assertIn("CPU", page.inner_text("#nodeText"))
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
            page.evaluate("endpointId='rec-CPU';serviceView()")  # as a click on its OCR row in 01 does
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
            page.evaluate("endpointId='rec-CPU';serviceView()")  # as a click on its OCR row in 01 does
            page.click("#serviceQuick")
            page.wait_for_function("retained && retained.id==='p1' && !current")
            self.assertNotIn("OTHER-DEVICE", page.inner_text("#offline"))
            self.assertEqual(page.evaluate("route().rec"), "UHD770")
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/start", lambda r: r.fulfill(status=409, json={"error": "busy"}))
            page.wait_for_selector("#serviceQuick:enabled")
            services[-2]["state"] = "stopped"
            page.evaluate("refreshServices()")
            card.click()
            page.click('[data-role="rec"]')
            self.assertIn("未启动", page.inner_text("#nodeText"))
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
