import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import sysload as load


class LoadTests(unittest.TestCase):
    def samples(self, folder):
        path = Path(folder)/"host.jsonl"
        rows = []
        for i in range(100):
            ts = 1_000_000+i*200
            rows.append(dict(source="cpu", ts=ts, ram_gb=10.0, cores=[dict(kind="P", ids=[0, 1], percent=50.0, logical=[60.0, 40.0])]))
            if i % 5 == 0:
                rows.append(dict(source="svc", ts=ts, groups={"busy": dict(cpu=80.0, host_gb=2.0), "idle": dict(cpu=0.0, host_gb=0.0)}))
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), "utf-8")
        return path

    def test_cut_keep_and_lanes(self):
        with tempfile.TemporaryDirectory() as folder:
            view = dict(rows=[dict(ts=dict(total=1_004_000, plan=1_004_000, answer=1_005_000, ttft=1_005_000),
                                   ms=dict(total=3000, plan=1000, answer=2000, ttft=100))])
            data = load.stored(Path(folder)/"kept", "t", lambda: load.of_task(self.samples(folder), view))
            self.assertEqual(data["task"], [1_004_000, 1_007_000])
            self.assertEqual([b[2] for b in data["lanes"][0]["bars"]], ["plan", "answer"])
            charts = {c["title"]: c for c in data["charts"]}
            names = [line["name"] for line in charts["CPU 按服务（按逻辑线程计）"]["lines"]]
            self.assertEqual(names, ["整机", "busy"], "a service at nothing is left out")
            self.assertTrue(all(len(line["v"]) == data["size"] for c in data["charts"] for line in c["lines"]))
            # the sampler's file is gone, the kept copy stays
            self.assertEqual(load.stored(Path(folder)/"kept", "t", lambda: None), data)

    def test_two_cards_of_one_model_stay_two(self):
        records = [dict(source=f"GPU{i}", ts=1000, pci=f"0000:{bus}:00.0", name="B70", percent=percent, gb=gb)
                   for i, (bus, percent, gb) in enumerate((("03", 100, 20), ("83", 0, 2)))]
        records.append(dict(source="svc", ts=1000, groups={"llm": dict(
            gpu={"0000:03:00.0": 90, "0000:83:00.0": 10})}))
        charts = {c["title"]: c["lines"][0]["v"][0] for c in load.grid(records, 1000, 1200)["charts"]}
        self.assertEqual((charts["独显 B70 · 03 利用率"], charts["独显 B70 · 83 利用率"]), (100, 0))
        self.assertEqual((charts["独显 B70 · 03 显存"], charts["独显 B70 · 83 显存"]), (20, 2))
        self.assertEqual((charts["独显 · 03利用率按服务"], charts["独显 · 83利用率按服务"]), (90, 10))
        one = [c["title"] for c in load.grid(records[:1], 1000, 1200)["charts"]]
        self.assertIn("独显 B70 利用率", one)

    def test_an_older_copy_is_made_anew_only_while_the_samples_reach_all_of_it(self):
        def copy(values, **more):
            return dict(start=0, step=200, size=len(values),
                        charts=[dict(title="t", unit="%", lines=[dict(name="n", v=values)])], **more)
        whole, fresh = copy([1, 2, 3, None]), copy([4, 5, 6, None])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"t.json"
            path.write_text(json.dumps(whole), "utf-8")
            # gone, only the tail left, only the padding left: the file is not touched
            for left in (None, copy([None, None, 6, None]), copy([None, None, None, 7])):
                got = load.stored(folder, "t", lambda: left)
                self.assertEqual((got["charts"], got["note"]), (whole["charts"], load.OLD_NOTE), left)
                self.assertEqual(json.loads(path.read_text("utf-8")), whole)
            self.assertEqual(load.stored(folder, "t", lambda: fresh)["charts"], fresh["charts"])
            again = load.stored(folder, "t", lambda: self.fail("kept"))
            self.assertEqual(again["charts"], fresh["charts"])
            self.assertNotIn("note", again)

    def test_clearing_out_old_copies_never_fails_the_visitor(self):
        def make():
            return dict(charts=[1])
        real = Path.stat

        def stat(path, *args, **kwargs):
            if path.stem == "gone":  # removed by another visitor between the listing and the look
                path.unlink(missing_ok=True)
                raise FileNotFoundError(str(path))
            return real(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(load, "KEEP", 2):
            for name in ("a", "b", "c", "gone", "pinned"):
                (Path(folder)/(name+".json")).write_text("{}", "utf-8")
            os.utime(Path(folder)/"pinned.json", (1, 1))
            os.utime(Path(folder)/"a.json", (2, 2))
            with mock.patch.object(Path, "stat", stat):
                self.assertEqual(load.stored(folder, "new", make, ("pinned",))["charts"], [1])
            kept = sorted(p.stem for p in Path(folder).iterdir())
            self.assertEqual(len(kept), 3, kept)
            self.assertIn("pinned", kept)
            self.assertNotIn("a", kept)
            with mock.patch.object(Path, "unlink", side_effect=PermissionError("in use")) as unlink:
                load.trim(Path(folder), ())
            self.assertTrue(unlink.called)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(load, "KEEP", 1), \
                ThreadPoolExecutor(2) as pool:
            for _ in range(20):
                for done in [pool.submit(load.stored, folder, name, make) for name in ("x", "y")]:
                    self.assertEqual(done.result(timeout=10)["charts"], [1])

    def test_two_visitors_of_a_new_record_both_get_it(self):
        both = threading.Barrier(2)

        def make():
            both.wait(5)
            return dict(charts=[1])
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
            for _ in range(20):
                for path in Path(folder).iterdir():
                    path.unlink()
                for done in [pool.submit(load.stored, folder, "t", make) for _ in range(2)]:
                    try:
                        self.assertEqual(done.result(timeout=10)["charts"], [1])
                    except PermissionError:
                        if os.name != "nt":  # Windows refuses to replace a file that is being replaced
                            raise
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["t.json"])

    def test_many_short_requests_are_packed(self):
        rows = [dict(ts={"rerank": 1000+i*10}, ms={"rerank": 25}) for i in range(100)]
        lanes = load.task_lanes(rows)
        self.assertEqual((len(lanes), sum(len(l["bars"]) for l in lanes)), (3, 100))
        # a packed request keeps its stages, and no lane is dropped from the figures
        rows = [dict(ts={"plan": 1000, "answer": 1100}, ms={"plan": 100, "answer": 400}) for _ in range(20)]
        lanes = load.task_lanes(rows)
        self.assertEqual((len(lanes), {b[2] for l in lanes for b in l["bars"]}), (20, {"plan", "answer"}))


if __name__ == "__main__":
    unittest.main()
