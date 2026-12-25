import tempfile
import unittest
from pathlib import Path

import extra_models
from workbench import validate


class ExtraModelTests(unittest.TestCase):
    def test_discovery_needs_every_file_and_no_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ("tokenizer.json", "vision/1/model.xml", "vision/1/model.bin", "text/1/model.xml"):
                path = root/"siglip2"/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x")
            self.assertEqual(list(extra_models.discover(root)), [])
            (root/"siglip2/text/1/model.bin").write_text("x")
            self.assertEqual(list(extra_models.discover(root)), [("siglip", root/"siglip2")])

    def test_fit_pads_and_keeps_the_template_tail(self):
        short = extra_models.fit([1, 2, 3], 2)
        self.assertEqual(short["input_ids"].shape, (1, 256))
        self.assertEqual(short["last_idx"].tolist(), [2])
        long = extra_models.fit(list(range(400)), 5)
        self.assertEqual(long["last_idx"].tolist(), [255])
        self.assertEqual(long["input_ids"][0, -5:].tolist(), list(range(395, 400)))

    def test_requests_are_bounded(self):
        self.assertTrue(extra_models.valid("vl_rerank", ["q", ["d"]]))
        self.assertFalse(extra_models.valid("vl_rerank", ["q", ["d"]*33]))
        self.assertTrue(extra_models.valid("siglip", [["t"], []]))
        self.assertFalse(extra_models.valid("siglip", [["t"], [1]]))
        self.assertFalse(extra_models.valid("vl_embedding", ["t"]))

    def test_new_models_can_be_measured(self):
        for kind in extra_models.KINDS:
            self.assertIsNone(validate({"kind": "probe", "role": kind}, {}, 4))


if __name__ == "__main__":
    unittest.main()
