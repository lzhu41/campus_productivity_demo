import tempfile
import unittest
from pathlib import Path

import container_broker as broker
import igpu_llm


def machine(root, *roles):
    weights = Path(root).resolve()/"models"
    for role in roles:
        igpu_llm.folder(weights, role).mkdir(parents=True)
        (igpu_llm.folder(weights, role)/"graph.pbtxt").write_text('device: "GPU"')
    return weights


class IgpuLlmTests(unittest.TestCase):
    def test_a_unit_appears_where_its_folder_is_and_uses_its_tested_image(self):
        with tempfile.TemporaryDirectory() as root:
            weights = machine(root, "llm_qwen4")
            units = broker.units(weights=weights)
            unit = units["UHD770/llm_qwen4"]
            self.assertNotIn("UHD770/llm_9b_int4", units)
            self.assertEqual(broker.image_of(unit)[1], igpu_llm.OVMS_WEEKLY)
            self.assertIn("Qwen4-35B-A3B-int4", broker.command(unit, {}))
            self.assertEqual(broker.base_dir(weights, unit), weights/"llm"/"qwen4-35b-a3b-int4")

    def test_page_choice_and_run_config(self):
        self.assertEqual(igpu_llm.role_of(igpu_llm.ident("llm_9b_int8")), "llm_9b_int8")
        self.assertIsNone(igpu_llm.role_of("B70/vLLM"))
        self.assertEqual(igpu_llm.config("llm_9b_int4")["url"], "http://127.0.0.1:39131/v3/chat/completions")


if __name__ == "__main__":
    unittest.main()
