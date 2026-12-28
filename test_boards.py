from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import boards
from ingest import InputError


BASE = dict(name="默认", ids=list(boards.DEFAULT))


class Boards(unittest.TestCase):
    def test_list_and_combinations(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"boards.json"
            self.assertEqual(boards.read(path), dict(list=list(boards.DEFAULT), active="默认", combos=[BASE]))
            boards.change(path, dict(action="add", id="CPU/a"))
            state = boards.change(path, dict(action="save", name=" ocr ", ids=["CPU/a", "B70/b", "CPU/a"]))
            self.assertEqual(state["combos"], [BASE, dict(name="ocr", ids=["CPU/a", "B70/b"])])
            self.assertEqual(state["active"], "ocr")
            # editing the list leaves the saved combination alone until it is saved again
            state = boards.change(path, dict(action="remove", id="B70/b"))
            self.assertEqual((state["list"], state["combos"][1]["ids"]), (["CPU/a"], ["CPU/a", "B70/b"]))
            state = boards.change(path, dict(action="load", name="ocr"))
            self.assertEqual(state["list"], ["CPU/a", "B70/b"])
            boards.change(path, dict(action="save", name="chat", ids=["B70/b"]))
            state = boards.change(path, dict(action="rename", name="ocr", to="OCR"))
            self.assertEqual([c["name"] for c in state["combos"]], ["默认", "OCR", "chat"])
            with self.assertRaises(InputError):
                boards.change(path, dict(action="rename", name="OCR", to="chat"))
            state = boards.change(path, dict(action="delete", name="chat"))
            self.assertEqual((state["active"], state["list"]), (None, ["B70/b"]))
            for bad in (dict(action="load", name="gone"), dict(action="save", name="x", ids=[]),
                        dict(action="save", name="", ids=["a"]), dict(action="add", id=1),
                        dict(action="start", id="a"), dict(action="add", id="a", more=1)):
                with self.assertRaises(InputError):
                    boards.change(path, bad)
            self.assertEqual(boards.read(path), state)

    def test_route(self):
        import web
        from workbench import Workbench
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
            root = Path(tmp).resolve()
            server.desk, server.boards = Workbench(root/"workspaces", 1), root/"boards.json"
            threading.Thread(target=server.serve_forever, daemon=True).start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            token, _ = server.desk.session(None, True)

            def call(data=None, page=True):
                headers = {"Content-Type": "application/json", "X-Workspace": token}
                if page:
                    headers["X-Campus-UI"] = "1"
                url = f"http://127.0.0.1:{server.server_address[1]}/board"
                body = None if data is None else json.dumps(data).encode()
                try:
                    with opener.open(urllib.request.Request(url, body, headers), timeout=5) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as exc:
                    return exc.code, None
            try:
                self.assertEqual(call()[1], dict(list=list(boards.DEFAULT), active="默认", combos=[BASE]))
                self.assertEqual(call(dict(action="add", id="CPU/a"), page=False)[0], 403)
                self.assertEqual(call(dict(action="add", id="CPU/a"))[1]["list"], [*boards.DEFAULT, "CPU/a"])
                self.assertEqual(call(dict(action="load", name="none"))[0], 400)
                self.assertEqual(call()[1]["list"], [*boards.DEFAULT, "CPU/a"])
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
