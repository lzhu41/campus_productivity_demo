import csv
import io
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

import metrics_export
import monitor

NOW = 1_800_000_000_000


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"host.jsonl"

    def write(self, path, ages, source="cpu", unfinished=""):
        path.write_text("".join(json.dumps(dict(
            source=source, ts=NOW-age*1000,
            cores=[dict(kind="P", ids=[0, 1], percent=age)]))+"\n" for age in ages)+unfinished)

    def read(self, minutes):
        data = metrics_export.archive(self.path, minutes, NOW, dict(name="测试机"))
        with zipfile.ZipFile(io.BytesIO(data)) as zipped:
            return {name: zipped.read(name).decode("utf-8-sig") for name in zipped.namelist()}

    def test_window_spans_the_rotated_file_and_skips_the_unfinished_line(self):
        self.write(self.path.with_name("host.jsonl.1"), [900, 400, 200])
        self.write(self.path, [100, 1], unfinished='{"source":"cpu","ts":')
        files = self.read(5)
        rows = list(csv.DictReader(io.StringIO(files["cpu.csv"])))
        self.assertEqual([r["cores.P0.percent"] for r in rows], ["200", "100", "1"])
        self.assertEqual(len(files["raw.jsonl"].splitlines()), 3)
        self.assertEqual(json.loads(files["info.json"])["records"], {"cpu": 3})

    def test_blocks_do_not_split_lines(self):
        self.write(self.path, range(200, 0, -1))
        block, metrics_export.BLOCK = metrics_export.BLOCK, 37
        self.addCleanup(setattr, metrics_export, "BLOCK", block)
        self.assertEqual(len(self.read(5)["raw.jsonl"].splitlines()), 200)

    def test_no_samples_still_gives_an_archive(self):
        self.write(self.path, [])
        self.assertEqual(sorted(self.read(5)), ["info.json", "raw.jsonl"])


class PauseTests(unittest.TestCase):
    def test_nothing_is_collected_while_the_flag_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            busy = monitor.busy_flag(Path(folder)/"host.jsonl")
            self.assertEqual(monitor.service_period(busy, 0), 1)
            busy.touch()
            now = busy.stat().st_mtime
            self.assertEqual((monitor.service_period(busy, now+1), monitor.service_period(busy, now+11)), (.5, 1))
            self.assertEqual((monitor.highest(0.0, 86.0), monitor.highest(None, 0.0), monitor.highest(None, None)), (86.0, 0.0, None))
            for name, value in (("drm/card1/gt_act_freq_mhz", 1600), ("tile0/gt0/freq0/act_freq", 900)):
                path = Path(folder)/"igpu"/name  # a PCI address is no file name on Windows
                path.parent.mkdir(parents=True)
                path.write_text(f"{value}\n")
                self.assertEqual(monitor.actual_mhz("igpu", Path(folder)), 1600)
            flag = monitor.pause_flag(Path(folder)/"host.jsonl")
            stop, sessions = threading.Event(), []

            def collect():
                sessions.append(flag.exists())
                flag.touch()  # paused from the page during the first session

            flag.touch()
            threading.Timer(.2, flag.unlink).start()
            threading.Timer(1.6, stop.set).start()
            monitor.supervise(flag, stop, collect)
            self.assertEqual(sessions, [False])


if __name__ == "__main__":
    unittest.main()
