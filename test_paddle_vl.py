import base64
from pathlib import Path
import tempfile
import unittest

import container_broker
import extra_models
import library
import paddle_vl
import vllm_pooling


class BackendTests(unittest.TestCase):
    def test_each_pipeline_gets_its_layout_model_and_recogniser(self):
        folder = Path("/w/paddleocr-vl")
        self.assertEqual(paddle_vl.backend(folder, "GPU.0", "ocr_vl"),
                         (folder/"PP-DocLayoutV4", ("ov", folder/"base", "GPU.0")))
        self.assertEqual(paddle_vl.backend(folder, "http://127.0.0.1:39343/v1", "ocr_vl"),
                         (folder/"PP-DocLayoutV4", ("url", "http://127.0.0.1:39343/v1")))
        self.assertEqual(paddle_vl.backend(folder, "GPU.1", "ocr_vlov"),
                         (folder/paddle_vl.OV_LAYOUT, ("zhaohb", folder/"base", "GPU.1")))

    def test_both_are_whole_pipelines_of_a_build(self):
        self.assertEqual([library.WHOLE[impl] for impl in ("vl", "vlov")], ["ocr_vl", "ocr_vlov"])
        for kind in ("ocr_vl", "ocr_vlov", "vllm_ocrvl"):
            self.assertIn(kind, extra_models.KINDS)
            self.assertIn(kind, extra_models.UNITS)

    def test_the_vllm_recogniser_is_a_small_b70_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            unit = container_broker.units(weights=Path(tmp))["B70/vllm_ocrvl"]
        self.assertEqual((unit.port, unit.folder), (39343, "PaddleOCR-VL-1.8-0.9B"))
        command = container_broker.command(unit, {})
        self.assertNotIn("pooling", command)
        self.assertEqual(command[command.index("--gpu-memory-utilization")+1],
                         str(vllm_pooling.MODELS["vllm_ocrvl"][2]))

    def test_a_single_model_test_sends_one_page_and_wants_text(self):
        args, check = extra_models.sample("vllm_ocrvl", dict(value=b"png"))
        self.assertEqual(args, (base64.b64encode(b"png").decode(),))
        self.assertTrue(check("文字"))
        self.assertFalse(check(""))


if __name__ == "__main__":
    unittest.main()
