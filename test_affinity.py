import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import affinity
import ir_worker
from ingest import InputError
from native_pool import Child, Pool


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.files = {"online": "0-4,8-9", "cpu_core": "0-1,8-9", "cpu_atom": "2-4",
                      "cpu0": "0,8", "cpu8": "0,8", "cpu9": "1,9", "cpu3": "3"}

        def read(path, encoding):
            key = (path.parent.parent.name if path.name == "thread_siblings_list"
                   else path.parent.name if path.name == "cpus" else path.name)
            if key not in self.files:
                raise FileNotFoundError
            return self.files[key]

        self.enterContext(patch.object(Path, "read_text", read))
        self.enterContext(patch.object(os, "sched_getaffinity", create=True, return_value={0, 3, 8, 9}))

    def test_allowed_siblings_and_hybrid_pmu(self):
        self.assertEqual(affinity.topology(), dict(total=3, p=2, e=1, cores=[
            dict(kind="P", cpus=[0, 8]), dict(kind="E", cpus=[3]), dict(kind="P", cpus=[9])]))
        self.assertEqual(affinity.resolve(dict(mode="auto")), [0, 3, 8, 9])
        self.assertEqual(affinity.resolve(dict(mode="total", total=1)), [0, 8])
        self.assertEqual(affinity.resolve(dict(mode="split", p=2, e=0)), [0, 8, 9])
        self.assertEqual(affinity.resolve(dict(mode="split", p=0, e=1)), [3])

    def test_no_type_guess_or_inconsistent_smt(self):
        del self.files["cpu_core"]
        self.assertEqual(affinity.topology()["cores"][0]["kind"], "?")
        with self.assertRaises(InputError):
            affinity.resolve(dict(mode="split", p=1, e=0))
        self.files["cpu8"] = "8"
        with self.assertRaises(InputError):
            affinity.topology()

    def test_strict_counts_and_fields(self):
        for settings in (None, [], {}, {"mode": []}, dict(mode="auto", cpus=[1]),
                         dict(mode="total", total=1, argv=[]), dict(mode="split", e=1),
                         dict(mode="split", p=0, e=0), dict(mode="split", p=3, e=0),
                         dict(mode="split", p=-1, e=1), dict(mode="split", p=True, e=0),
                         *(dict(mode="total", total=n) for n in (False, 0, -1, 4, 1.0, "1"))):
            with self.subTest(settings=settings), self.assertRaises(InputError):
                affinity.resolve(settings)


class EnforcementTests(unittest.TestCase):
    def test_binding_precedes_threads_and_model_load(self):
        events = []
        settings = dict(mode="total", total=1)
        control = Mock()
        control.recv.return_value = b'["folder","CPU","det","token","id",{"mode":"total","total":1}]'
        self.enterContext(patch.dict(sys.modules, resource=Mock()))
        self.enterContext(patch.object(sys, "argv", ["worker", "3"]))
        self.enterContext(patch.object(ir_worker.socket, "socket", return_value=control))
        self.enterContext(patch.object(ir_worker.threading, "Thread",
                                       side_effect=lambda **kw: events.append("thread") or Mock()))
        self.enterContext(patch.object(affinity, "bind_worker",
                                       side_effect=lambda s: events.append(s) or [0]))
        self.enterContext(patch.object(ir_worker, "load",
                                       side_effect=lambda *args: events.append("load")))
        self.enterContext(patch.object(affinity, "verify", return_value=False))
        with self.assertRaisesRegex(RuntimeError, "not verified"):
            ir_worker.main()
        self.assertEqual(events, [settings, "thread", "load"])
        control.sendall.assert_not_called()

    def test_every_thread_and_exact_leader(self):
        masks = {10: {1, 2}, 11: {1}, 12: {2}}
        with patch.object(os, "listdir", return_value=["10", "11", "12"]), \
                patch.object(os, "sched_getaffinity", create=True, side_effect=masks.get):
            self.assertTrue(affinity.verify(10, [1, 2]))
            masks[12] = {2, 3}
            self.assertFalse(affinity.verify(10, [1, 2]))
            masks[12], masks[10] = {2}, {1}
            self.assertFalse(affinity.verify(10, [1, 2]))

    @unittest.skipUnless(sys.platform == "linux", "Linux scheduler required")
    def test_real_binding_in_isolated_child(self):
        before = os.sched_getaffinity(0)
        subprocess.run([sys.executable, "-B", "-c", """
import os, threading, affinity
cpus = affinity.bind_worker(dict(mode='total', total=1))
done = threading.Event()
thread = threading.Thread(target=done.wait, daemon=True)
thread.start()
assert set(cpus) == os.sched_getaffinity(thread.native_id)
assert affinity.verify(os.getpid(), cpus)
done.set()
thread.join()
"""], check=True, timeout=15)
        self.assertEqual(os.sched_getaffinity(0), before)


class PoolTests(unittest.TestCase):
    spec = (Path("model"), "CPU", "embedding")

    def setUp(self):
        self.enterContext(patch.object(sys, "platform", "linux"))
        self.enterContext(patch.object(affinity, "topology", return_value=dict(
            total=2, p=1, e=1, cores=[dict(kind="P", cpus=[0, 2]), dict(kind="E", cpus=[1])])))
        self.enterContext(patch.object(Child, "healthy", return_value=True))
        self.verify = self.enterContext(patch.object(affinity, "verify", return_value=True))

        def launch(child):
            child.proc = Mock(pid=100)
            child.proc.poll.return_value = None
            if child.settings == dict(mode="total", total=2):
                raise RuntimeError

        self.enterContext(patch.object(Child, "launch", launch))
        self.pool = Pool()
        self.addCleanup(self.pool.close)

    def test_apply_from_stopped_then_reload(self):
        self.assertEqual(self.pool.state("a")["state"], "stopped")
        settings = dict(mode="split", p=0, e=1)
        self.pool.apply("a", self.spec, settings)
        first = self.pool.state("a")
        self.assertEqual(first["state"], "online")
        self.assertEqual(first["affinity"], settings)
        self.assertEqual(first["cpus"], [1])
        self.pool.apply("a", self.spec, dict(mode="total", total=1))
        second = self.pool.state("a")
        self.assertNotEqual(second["instance"], first["instance"])
        self.assertEqual(second["cpus"], [0, 2])
        self.assertTrue(self.pool.check("a"))

    def test_apply_and_rollback(self):
        self.pool.start("a", self.spec)
        original = self.pool.state("a")
        with self.assertRaises(InputError):
            self.pool.apply("a", self.spec, dict(mode="auto", cpus=[1]))
        self.assertEqual(original, self.pool.state("a"))
        settings = dict(mode="split", p=1, e=0)
        self.pool.apply("a", self.spec, settings)
        before = self.pool.state("a")
        self.assertNotEqual(before["instance"], original["instance"])
        self.assertEqual(before["cpus"], [0, 2])
        self.assertTrue(before["verified"])
        self.pool.start("a", self.spec)
        self.assertEqual(before, self.pool.state("a"))
        with self.assertRaisesRegex(InputError, "restored"):
            self.pool.apply("a", self.spec, dict(mode="total", total=2))
        after = self.pool.state("a")
        self.assertNotEqual(before["instance"], after["instance"])
        self.assertEqual(after["affinity"], settings)
        self.assertTrue(self.pool.check("a"))
        self.verify.return_value = False
        self.assertFalse(self.pool.check("a"))
        self.assertFalse(self.pool.state("a")["verified"])
        self.assertEqual(self.pool.state("a")["cpus"], [])

    def test_gpu_unbound(self):
        spec = (Path("model"), "GPU.0", "embedding")
        self.pool.start("gpu", spec)
        self.assertTrue(self.pool.check("gpu"))
        self.verify.assert_not_called()
        with self.assertRaises(InputError):
            self.pool.apply("gpu", spec, dict(mode="auto"))
