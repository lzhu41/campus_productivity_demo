import asyncio
import tempfile
import unittest
from pathlib import Path

import container_broker as broker
import ovms_extra
import vllm_pooling
from services import External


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


class RetiredTest(unittest.TestCase):
    def test_vl_variants_are_gone_but_keep_their_ports(self):
        for name in ovms_extra.RETIRED:
            self.assertNotIn(name, ovms_extra.VARIANTS)
        self.assertEqual(ovms_extra.port("std_doc_ori", "CPU")-ovms_extra.port("ov_whisper", "CPU"),
                         ovms_extra.ORDER.index("std_doc_ori"))
        self.assertLess(ovms_extra.ORDER.index("ov_vl_rerank"), ovms_extra.ORDER.index("std_doc_ori"))


class RerankTurnTest(unittest.TestCase):
    """Server-backed rerankers take calls side by side; an in-process worker takes turns."""

    def peak(self, concurrent):
        running, peak = 0, 0

        class Model:
            async def infer(self, query, docs):
                nonlocal running, peak
                running += 1
                peak = max(peak, running)
                await asyncio.sleep(.01)
                running -= 1
                return [(i, 1.0) for i in range(len(docs))]

        async def main():
            api = External(dict(doc=dict(model="m"), query=dict(model="m")), None)
            api.native["rerank"] = Model()
            api.native["rerank"].concurrent = concurrent
            await asyncio.gather(*(api.rank("q", ["a", "b", "c"]) for _ in range(4)))
        asyncio.run(main())
        return peak

    def test_only_in_process_models_take_turns(self):
        self.assertEqual(self.peak(False), 1)
        self.assertEqual(self.peak(True), 4)
        self.assertTrue(ovms_extra.Client.concurrent and vllm_pooling.Client.concurrent)


if __name__ == "__main__":
    unittest.main()
