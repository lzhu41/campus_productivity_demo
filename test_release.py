import base64
import socket
import tempfile
import unittest
from pathlib import Path

import apply
import hub
from operator_access import allowed, drop_stale


def basic(token):
    return {"Authorization": "Basic "+base64.b64encode(("any:"+token).encode()).decode()}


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
