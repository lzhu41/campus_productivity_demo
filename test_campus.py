import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import campus
from services import Demo


class CaseOne(unittest.IsolatedAsyncioTestCase):
    async def test_round_trip(self):
        api = Demo()
        args = Namespace(text=None, audio=None, calendar=Path("samples/calendar.json"))
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            await campus.build(Path("samples/docs"), store, api)
            search = campus.load(store, api)
            hits = search(["实验"])
            self.assertEqual(len(hits), 10)
            self.assertEqual(len(await api.rank("实验", [d["text"] for d in hits])), 3)
            with patch("campus.calendar", wraps=campus.calendar) as tool:
                answer = await campus.ask(args, api, search, {})
                tool.assert_called_once()
            for expected in ("护目镜", "14:00", "[日程]", "[1] course/2030-04-08-lab.md#1"):
                self.assertIn(expected, answer)

    def test_reject_write_before_read(self):
        with self.assertRaises(ValueError):
            campus.calendar(Path("missing"), {"tool": "write", "date": "2030-04-08"})

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2030-04-08.TXT").write_text("甲" * 401, "utf-8-sig")
            first, second = campus.chunks(root)
            self.assertEqual((len(first["text"]), len(second["text"])), (400, 41))
            self.assertEqual(first["date"], "2030-04-08")
