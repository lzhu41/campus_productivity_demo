import tempfile
import unittest
from pathlib import Path

import container_broker as broker
import ovms_extra


class OvmsVariantTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        extra, ir, weights = self.root/"extra", self.root/"ir", self.root/"weights"
        for folder in (extra/"ppocrv5_mobile_int8/det/1", extra/"whisper_int8"):
            folder.mkdir(parents=True)
        for name in ("model.xml", "model.bin"):
            (extra/"ppocrv5_mobile_int8/det/1"/name).write_bytes(b"x")
        (extra/"whisper_int8/openvino_encoder_model.bin").write_bytes(b"x")
        for folder, target in (("whisper", "CPU"), ("uhd/whisper", "GPU")):
            (weights/folder).mkdir(parents=True)
            (weights/folder/"graph.pbtxt").write_text(f'target_device: "{target}"')
        ovms_extra.prepare(weights, extra, ir)
        self.weights = weights

    def test_only_prepared_variants_get_units(self):
        units = broker.units(weights=self.weights)
        added = sorted({u.role for u in units.values() if u.role in ovms_extra.VARIANTS})
        self.assertEqual(added, ["ov_det_mobile", "ov_whisper"])
        self.assertFalse([u for u in broker.units().values() if u.role in ovms_extra.VARIANTS])
        ports = [u.port for u in units.values()]
        self.assertEqual(len(ports), len(set(ports)))
        self.assertEqual(units["B70/llm"].port, 39127)  # adding variants must not move the large model

    def test_graph_follows_the_device_and_plain_ir_takes_a_flag(self):
        units = broker.units(weights=self.weights)
        self.assertIn('"GPU"', (broker.base_dir(self.weights, units["B70/ov_whisper"])/"graph.pbtxt").read_text())
        self.assertIn('"CPU"', (broker.base_dir(self.weights, units["CPU/ov_whisper"])/"graph.pbtxt").read_text())
        self.assertNotIn("--target_device", broker.command(units["B70/ov_whisper"], {}))
        self.assertIn("GPU", broker.command(units["B70/ov_det_mobile"], {}))
        self.assertEqual(ovms_extra.url("ov_det_mobile", "CPU").rsplit("/", 2)[-2], "ppocrv5_mobile_det_int8")


if __name__ == "__main__":
    unittest.main()
