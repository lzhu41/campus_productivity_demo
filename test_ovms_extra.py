import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


class MultimodalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.weights, extra = root/"weights", root/"extra"
        for name in ("siglip2", "qwen3vl_reranker"):
            for graph in ("vision", "image", "text"):
                (extra/name/graph/"1").mkdir(parents=True)
                for f in ("model.xml", "model.bin"):
                    (extra/name/graph/"1"/f).write_bytes(b"x")
        self.weights.mkdir()
        ovms_extra.prepare(self.weights, extra, root/"ir")

    def test_one_container_serves_every_graph_with_the_text_graph_last(self):
        self.assertFalse(ovms_extra.present(self.weights, "ov_vl_embedding"))
        with patch.object(broker, "NPU_NODE", Path(__file__)):
            units = broker.units(weights=self.weights)
        self.assertIn("NPU/ov_siglip", units)
        self.assertNotIn("NPU/ov_vl_rerank", units)  # the language graphs do not run there
        self.assertNotIn("B70/ov_vl_rerank", units)
        ports = [u.port for u in units.values()]
        self.assertEqual(len(ports), len(set(ports)))
        unit = units["UHD770/ov_vl_rerank"]
        self.assertTrue(broker.model_dir(self.weights, unit))
        self.assertEqual(broker.command(unit, {})[:2], ["--config_path", "/model/config.json"])
        found = json.loads((broker.base_dir(self.weights, unit)/"config.json").read_text())
        entries = [m["config"] for m in found["model_config_list"]]
        self.assertEqual([e["name"] for e in entries], ["vision", "image", "pair", unit.model])
        self.assertEqual({e["target_device"] for e in entries}, {"GPU"})
        self.assertEqual({e["plugin_config"]["EXECUTION_MODE_HINT"] for e in entries}, {"ACCURACY"})
        self.assertNotIn("plugin_config", ovms_extra.config("ov_vl_rerank", "CPU")["model_config_list"][0]["config"])
        self.assertNotIn("plugin_config", ovms_extra.config("ov_siglip", "UHD770")["model_config_list"][0]["config"])
        self.assertEqual(entries[2]["base_path"], "/model/image")
        self.assertIn("800", entries[2]["shape"]["ds"])

    def test_places_of_earlier_ports_are_kept(self):
        self.assertEqual(ovms_extra.port("std_doc_ori", "CPU")-ovms_extra.port("ov_whisper", "CPU"),
                         ovms_extra.ORDER.index("std_doc_ori"))
        self.assertLess(ovms_extra.ORDER.index("ov_vl_rerank"), ovms_extra.ORDER.index("std_doc_ori"))
        self.assertEqual(ovms_extra.ORDER[-2:], ["ov_siglip", "ov_siglip_int8"])

    def test_a_graph_speaks_binary_kserve(self):
        import numpy as np
        import openvino as ov
        import openvino.opset13 as ops
        x = ops.parameter([1, 3], np.int64, name="ids")
        path = self.weights/"g.xml"
        ov.save_model(ov.Model([ops.convert(x, "f32")], [x]), str(path))
        sent = []

        class Reply:
            def __init__(self, body):
                head = json.dumps(dict(outputs=[dict(name="out_0", shape=[1, 3])])).encode()
                self.headers = {"Inference-Header-Content-Length": str(len(head))}
                self.content = head+body

            def raise_for_status(self):
                pass

        class Http:
            def post(self, url, content, headers):
                size = int(headers["Inference-Header-Content-Length"])
                sent.append((url, json.loads(content[:size]), content[size:]))
                return Reply(np.array([1, 2, 3], "<f4").tobytes())

        graph = ovms_extra.Graph(Http(), "http://x", "m", path)
        self.assertEqual(graph({"ids": [[5, 6, 7]]})[0].tolist(), [[1, 2, 3]])
        url, head, body = sent[0]
        self.assertEqual(url, "http://x/v2/models/m/infer")
        self.assertEqual(head["inputs"][0]["datatype"], "INT64")
        self.assertEqual(head["outputs"], [dict(name=graph.outputs[0], parameters=dict(binary_data=True))])
        self.assertEqual(np.frombuffer(body, "<i8").tolist(), [5, 6, 7])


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
