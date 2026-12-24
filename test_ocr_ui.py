"""Optional browser regression: install Playwright and Chromium, or set BROWSER_CHANNEL=msedge."""
import os
from pathlib import Path
import unittest

from workbench import profile

try:
    from playwright.sync_api import sync_playwright
except ModuleNotFoundError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "optional Playwright browser test")
class OcrUi(unittest.TestCase):
    def test_logical_instances_and_saved_bindings(self):
        profiles = profile("demo", {})
        model = ["Embedding v2", "FP16", "-", 1, "OVMS", "CPU"]
        group = dict(id="embedding-v2", model=model[0], precision=model[1], framework=model[4],
                     device="CPU", state="online", busy=False, roles=["doc", "query_embedding"])
        instances = []
        options = {k: {} for k in group["roles"]}
        for i, choice in enumerate(("CPU", "legacy:CPU", "owned:CPU", "extra:CPU")):
            roles = group["roles"] if i % 2 == 0 else ["query_embedding"]
            row = dict(group, id=f"physical-{i}", name=f"Instance {i}", logical_id=group["id"],
                       choice=choice, roles=roles, owned=i >= 2, managed=i >= 2, node="P1",
                       url=f"http://127.0.0.1:{8000+i}", reason="Operator" if i >= 2 else "Shared",
                       state="stopped" if i == 3 else "online")
            if i == 3:
                row["defaults"] = {"mode": "auto"}
            instances.append(row)
            for role in roles:
                options[role][choice] = dict(device="CPU", model=True, profile=model, state="ready")
        group["instances"] = instances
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
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/topology", lambda r: r.fulfill(json=dict(total=4, p=4, e=0, cores=[])))
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=[group], observed_at=1700000000000, operator=True)))
            actions = []

            def action(r):
                actions.append(r.request.post_data_json)
                r.fulfill(json={"message": "ok"})

            page.route("**/service", action)
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceQuick:enabled")
            self.assertIn("1/1", page.inner_text("#serviceCounts"))
            self.assertIn("3/4", page.inner_text("#serviceCounts"))
            page.fill("#serviceSearch", "8003")
            self.assertEqual(page.locator("[data-endpoint]").count(), 1)
            page.select_option("#serviceFilter", "stopped")
            self.assertEqual(page.locator("[data-endpoint]").count(), 0)
            page.select_option("#serviceFilter", "online")
            page.click("#instanceSummary")
            self.assertEqual(page.locator("[data-instance]").count(), 4)
            page.click('[data-instance="physical-3"]')
            page.evaluate("refreshServices()")
            self.assertIn("8003", page.inner_text("#endpointUrl"))
            self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
            page.evaluate("window.confirm = () => ++window.confirmations === 1; window.confirmations=0")
            page.click("#serviceStart")
            self.assertEqual(page.evaluate("window.confirmations"), 2)
            self.assertFalse(actions)
            page.evaluate("window.confirm = () => true")
            page.click("#serviceStart")
            page.wait_for_selector("#serviceStart:enabled")
            self.assertEqual(actions[-1], dict(id="physical-3", action="start", confirm=True, extra=True))
            page.click("#deployment summary")
            page.click("#deployment button:last-of-type")
            page.wait_for_selector("#serviceStart:enabled")
            self.assertEqual(actions[-1], dict(id="physical-3", action="apply", confirm=True, extra=True,
                                              settings={"mode": "auto"}))
            page.click('[data-stage="query_embedding"]')
            self.assertEqual(page.locator("#engine option").count(), 1)
            page.click("#bindingDetails summary")
            self.assertEqual(page.locator("#binding option").count(), 3)
            page.select_option("#binding", "owned:CPU")
            page.keyboard.press("Escape")
            page.click("#save")
            page.click("#base")
            page.click("#restore")
            self.assertEqual(page.evaluate("route()"), dict(doc="CPU", query_embedding="owned:CPU"))
            instances[2]["state"] = "stopped"
            page.evaluate("refreshServices()")
            page.click('[data-stage="query_embedding"]')
            self.assertTrue(page.is_disabled("#quick"))
            self.assertEqual(page.evaluate("route().query_embedding"), "owned:CPU")
            page.keyboard.press("Escape")
            page.evaluate("localStorage.caseRoute=JSON.stringify({doc:'CPU',query_embedding:'CPU'})")
            page.click("#restore")
            self.assertEqual(page.evaluate("route().query_embedding"), "legacy:CPU")
            self.assertIn("legacy:CPU", page.inner_text("#migration"))
            page.click('[data-stage="doc"]')
            self.assertEqual(page.locator("#binding option").count(), 1)
            page.keyboard.press("Escape")
            session["previous"] = True
            page.reload()
            page.wait_for_selector("[data-endpoint]")
            self.assertTrue(page.is_disabled("#serviceQuick"))
            self.assertEqual(page.evaluate("endpointFor('query_embedding','CPU').id"), "physical-1")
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
            page.route("**/session", lambda r: r.fulfill(json=session))
            page.route("**/services", lambda r: r.fulfill(json=dict(
                services=services, operator=False, observed_at=1700000000000)))
            page.goto("http://fixture/")
            page.wait_for_selector("#serviceQuick:enabled")
            self.assertTrue(page.is_disabled("#serviceStop"))
            self.assertIn("Shared", page.get_attribute("#serviceStop", "title"))
            self.assertEqual(page.input_value("#serviceDuration"), "60")
            page.fill("#serviceSearch", "rec")
            self.assertEqual(page.locator("[data-endpoint]").count(), 2)
            page.fill("#serviceSearch", "")
            page.fill("#serviceDuration", "301")
            self.assertTrue(page.is_disabled("#serviceLatency"))
            self.assertTrue(page.is_enabled("#serviceQuick"))
            page.fill("#serviceDuration", "2")
            self.assertTrue(page.evaluate("""async () => {
                const root = document.querySelector('#serviceList'), row = root.querySelector('button');
                root.style.maxHeight='120px';
                row.focus();root.scrollTop=48;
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
            for width, columns in ((1440, 6), (1024, 3), (375, 1)):
                page.set_viewport_size(dict(width=width, height=900))
                xs = page.locator("#offline article").evaluate_all("a=>a.map(n=>n.offsetLeft)")
                self.assertEqual(len(set(xs)), columns)
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth<=innerWidth"))
            card.click()
            page.click('[data-role="rec"]')
            page.select_option("#engine", "UHD770")
            page.click('[data-role="det"]')
            self.assertEqual(page.input_value("#engine"), "CPU")
            page.keyboard.press("Escape")
            page.click("#save")
            page.click("#base")
            page.click("#restore")
            self.assertIn("iGPU", card.inner_text())
            self.assertIn("识别", page.locator("#topology .chip").nth(1).inner_text())
            card.press("Enter")
            page.click('[data-role="rec"]')
            page.select_option("#metric", "throughput")
            self.assertEqual(page.input_value("#duration"), "60")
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
                                        ("#serviceThroughput", "throughput", 2)):
                with page.expect_request("**/start") as request:
                    page.click(selector)
                self.assertEqual(request.value.post_data_json, dict(kind="probe", role="rec",
                                 mode=metric, parallel=n, duration_s=2, route=dict(det="CPU", rec="CPU")))
                page.wait_for_selector("#serviceQuick:enabled")
            self.assertEqual(page.evaluate("route().rec"), "UHD770")
            services[-1]["state"] = "stopped"
            page.evaluate("refreshServices()")
            card.click()
            page.click('[data-role="rec"]')
            self.assertEqual(page.locator('#engine option[value="UHD770"]').count(), 0)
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
            page.wait_for_selector("#offlineTrial:enabled")
            self.assertTrue(page.is_visible("#noIndex"))
            page.click("#offlineTrial")
            page.wait_for_selector("#offlineWarm:enabled")
            self.assertTrue(page.is_disabled("#offlineRun"))
            page.click("#offlineWarm")
            page.wait_for_selector("#offlineRun:enabled")
            self.assertEqual(calls, ["preview", "trial", "preview", "prepare"])
            job = dict(id="built", kind="build", status="done", phase="done", options={"sample": True},
                       rows=[], profile=profiles, route=page.evaluate("route()"), summary=dict(total_ms=22))
            session.update(indexes={"built": "Sample"}, index_models={"built": profiles["query_embedding"][:2]},
                           jobs=[dict(id="built", kind="build", status="done")])
            page.route("**/start", lambda r: r.fulfill(json={"id": "built"}))
            page.route("**/poll", lambda r: r.fulfill(json={"job": job}))
            page.click("#offlineRun")
            page.wait_for_selector("#onlineWarm:enabled")
            self.assertEqual(page.input_value("#index"), "built")
            self.assertTrue(page.is_disabled("#onlineRun"))
            self.assertTrue(page.is_enabled("#export"))
            self.assertIn("22", page.inner_text("#summary"))
            browser.close()
