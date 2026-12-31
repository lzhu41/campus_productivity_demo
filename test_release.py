import base64
import socket
import tempfile
import threading
import unittest
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import apply
import hub
from operator_access import allowed, drop_stale


def basic(token):
    return {"Authorization": "Basic "+base64.b64encode(("any:"+token).encode()).decode()}


class FakePage:
    def __init__(self, hold=None, services=None):
        self.hold, self.services, self.asked, self.head = hold, services, [], {}

    def call(self, path, data=None, timeout=90):
        if path == "maintenance":
            self.asked.append(data["action"])
            if self.hold:
                raise self.hold
            return dict(held=True)
        self.asked.append(path)
        reply = dict(services=[dict(id="a", state="stopped", name="a")]) if self.services is None else self.services
        if isinstance(reply, BaseException):
            raise reply
        return reply


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and hasattr(__import__("os"), "getuid"), "Linux only")
    def test_only_a_socket_nobody_listens_on_is_removed(self):
        stale, live, plain = self.root/"stale", self.root/"live", self.root/"plain"
        with socket.socket(socket.AF_UNIX) as gone:
            gone.bind(str(stale))
        plain.write_text("keep")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(live))
            server.listen(1)
            for path in (stale, live, plain, self.root/"missing"):
                drop_stale(path)
            self.assertEqual([stale.exists(), live.exists(), plain.exists()], [False, True, True])

    def test_access_is_open_until_a_token_file_exists(self):
        path = self.root/"access-token"
        self.assertTrue(allowed(path, {}))
        path.write_text("secret-1\n")
        self.assertFalse(allowed(path, {}))
        self.assertFalse(allowed(path, basic("secret-2")))
        self.assertFalse(allowed(path, {"Authorization": "Basic %%%"}))
        self.assertTrue(allowed(path, basic("secret-1")))

    def test_update_waits_for_work_and_remembers_in_process_models(self):
        rows = [dict(id="CPU/OVMS/rerank", state="online", name="CPU/OVMS/rerank"),
                dict(id="siglip:CPU", state="online", name="Runtime · siglip:CPU"),
                dict(id="x:CPU", state="stopped", name="GenAI · x:CPU")]
        self.assertEqual(apply.idle(rows), [("siglip:CPU", None)])
        with self.assertRaises(SystemExit):
            apply.idle(rows+[dict(id="B70/vLLM", state="loading", name="B70/vLLM")])

    def switching(self, page, write_units=True, fail=None, old_answers=True, state=None):
        """Run apply.switch on fixtures, with `fail` = (step, exception) raised once at that step."""
        home = self.root/"home"
        units = home/".config/systemd/user"
        units.mkdir(parents=True)
        for name in apply.UNITS[:2]:  # the third unit is new in this release
            (units/f"{name}.service").write_text("old "+name)
        old, new = self.root/"releases"/"old", self.root/"releases"/"new"
        for folder, version in ((old, "aaa"), (new, "bbb")):
            folder.mkdir(parents=True)
            (folder/"VERSION").write_text(version+" 2026-12-31", "utf-8")
        (self.root/"private").mkdir()
        (self.root/"private"/"site.json").write_text("{}", "utf-8")
        self.pointer, self.commands, failed = str(old), [], []

        def step(name):
            if fail and fail[0] == name and not failed:
                failed.append(name)
                raise fail[1]

        def point(root, folder):
            step("point")
            self.pointer = str(folder)

        def systemctl(*args):
            self.commands.append(args[0])
            step(args[0])

        def write(path, text, *args, **kw):
            if path.name == apply.UNITS[1]+".service" and text.startswith("new"):
                step("write")
            return real_write(path, text, *args, **kw)

        def answers(page, version):
            return version == "bbb" and not (fail and fail[0] == "page") or version == "aaa" and old_answers

        real_write = Path.write_text
        with mock.patch.object(apply, "point", point), mock.patch.object(apply, "systemctl", systemctl), \
                mock.patch.object(apply, "answers", answers), mock.patch.object(apply, "active", mock.Mock(side_effect=state, return_value=True)), \
                mock.patch.object(apply.os, "readlink", lambda path: self.pointer), \
                mock.patch.object(Path, "is_symlink", lambda path: path == self.root/"running"), \
                mock.patch.object(Path, "home", lambda: home), mock.patch.object(Path, "write_text", write), \
                mock.patch.object(apply.provision, "serves_from_card", lambda site: False), \
                mock.patch.object(apply.provision, "units", lambda *a, **kw: {n: n for n in apply.UNITS}), \
                mock.patch.object(apply.provision, "unit_file", lambda command, workdir: "new "+command):
            apply.switch(self.root, new, write_units, page)
        return units

    def assert_untouched(self):
        units = self.root/"home"/".config/systemd/user"
        self.assertEqual(self.pointer, str(self.root/"releases"/"old"))
        self.assertEqual([(units/f"{n}.service").read_text() for n in apply.UNITS[:2]],
                         ["old "+n for n in apply.UNITS[:2]])
        self.assertFalse((units/f"{apply.UNITS[2]}.service").exists())

    def test_a_page_that_cannot_be_shown_idle_is_not_switched(self):
        for reply in (TimeoutError(), ValueError("not JSON"), {}, [1], dict(services=[]), dict(services={})):
            with self.subTest(reply=reply):
                self.setUp()
                page = FakePage(services=reply)
                with self.assertRaisesRegex(SystemExit, "无法确认"):
                    self.switching(page)
                self.assert_untouched()
                self.assertEqual(self.commands, [])
                self.assertEqual(page.asked, ["begin", "services", "end"])

    def test_only_a_service_that_is_certainly_down_needs_no_check(self):
        def shown(text, code=0):
            done = mock.Mock(returncode=code, stdout=text)
            with mock.patch.object(apply.subprocess, "run", return_value=done), \
                    mock.patch.object(apply.os, "getuid", lambda: 0, create=True):
                return apply.active()
        self.assertTrue(shown("LoadState=loaded\nActiveState=active\n"))
        for down in ("LoadState=loaded\nActiveState=inactive\n", "LoadState=loaded\nActiveState=failed\n",
                     "LoadState=not-found\nActiveState=inactive\n"):
            self.assertFalse(shown(down))
        for text, code in (("", 1), ("", 0), ("LoadState=loaded\nActiveState=activating\n", 0),
                           ("LoadState=loaded\nActiveState=deactivating\n", 0),
                           ("LoadState=error\nActiveState=inactive\n", 0)):
            with self.subTest(text=text), self.assertRaisesRegex(SystemExit, "无法确认"):
                shown(text, code)

    def test_a_state_that_cannot_be_read_changes_nothing(self):
        page = FakePage()
        with self.assertRaisesRegex(SystemExit, "无法确认"):
            self.switching(page, state=SystemExit("无法确认页面服务状态"))
        self.assert_untouched()
        self.assertEqual((self.commands, page.asked), ([], []))

    def test_a_page_with_a_task_refuses_the_hold(self):
        page = FakePage(hold=urllib.error.HTTPError("u", 409, "busy", {}, None))
        with self.assertRaisesRegex(SystemExit, "有任务"):
            self.switching(page)
        self.assert_untouched()
        self.assertEqual(self.commands, [])

    def test_an_older_page_without_the_hold_is_still_updated(self):
        units = self.switching(FakePage(hold=urllib.error.HTTPError("u", 404, "none", {}, None)))
        self.assertEqual(self.pointer, str(self.root/"releases"/"new"))
        self.assertEqual((units/f"{apply.UNITS[2]}.service").read_text(), "new "+apply.UNITS[2])

    def test_every_step_of_a_switch_rolls_back(self):
        for stage in ("point", "write", "daemon-reload", "restart", "page"):
            with self.subTest(stage=stage):
                self.setUp()
                with self.assertRaisesRegex(SystemExit, "已回退到之前的版本"):
                    self.switching(FakePage(), fail=(stage, OSError(stage)))
                self.assert_untouched()
                self.assertEqual(self.commands[-1], "restart")

    def test_a_rollback_that_fails_is_reported_apart(self):
        with self.assertRaisesRegex(SystemExit, "回退也失败.*旧版本页面没有正常响应"):
            self.switching(FakePage(), fail=("page", OSError()), old_answers=False)

    def test_the_hold_takes_the_task_slot(self):
        import web
        from workbench import Workbench
        with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
            server.desk = Workbench(self.root.resolve()/"workspaces", 1)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            page = apply.Page(self.root, f"http://127.0.0.1:{server.server_address[1]}/")
            try:
                self.assertTrue(apply.maintenance(page, "begin"))
                self.assertTrue(server.desk.slot.locked())
                with self.assertRaisesRegex(SystemExit, "有任务"):
                    apply.maintenance(page, "begin")
                apply.release(page, True)
                self.assertFalse(server.desk.slot.locked())
                apply.release(page, True)  # nothing held: nothing to let go
                self.assertFalse(server.desk.slot.locked())
            finally:
                server.shutdown()

    def test_one_update_at_a_time(self):
        desk = hub.Hub(self.root/"hub")
        desk.items = [dict(name=n, host=f"10.0.0.{i}", user="intel", port=8900+i, state="就绪")
                      for i, n in enumerate("ab")]
        self.assertEqual([p["name"] for p in desk.queue(["b", "a"])], ["b", "a"])
        with self.assertRaises(ValueError):
            desk.queue(["a"])
        with self.assertRaises(ValueError):
            desk.reserve("c", "10.0.0.9", "intel")


if __name__ == "__main__":
    unittest.main()
