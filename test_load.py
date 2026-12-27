import json
import tempfile
import unittest
from pathlib import Path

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
