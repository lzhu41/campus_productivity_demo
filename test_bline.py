import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import bline
import container_broker as broker
from deployment_config import defaults, validate_settings
from ingest import InputError
from services import External, json_object


def machine(root):
    weights = Path(root)/"models"
    (weights/bline.FOLDER).mkdir(parents=True)
    (weights/bline.FOLDER/"config.json").write_text("{}")
    return weights.resolve()


class BLineTests(unittest.TestCase):
    def test_listed_only_where_the_checkpoint_is_and_the_machine_has_its_own_card(self):
        with tempfile.TemporaryDirectory() as root:
            weights = machine(root)
            self.assertIn(bline.BROKER, broker.units(weights=weights))
            self.assertNotIn(bline.BROKER, broker.units(weights=Path(root)))
            self.assertNotIn(bline.BROKER, broker.units(weights=weights, igpu_llm=True))

    def test_key_is_made_once_and_run_config_points_at_it(self):
        with tempfile.TemporaryDirectory() as root:
            weights = machine(root)
            key = bline.ensure_key(weights).read_text()
            self.assertEqual(bline.ensure_key(weights).read_text(), key)
            self.assertEqual(bline.headers(bline.key_file(weights)), {"Authorization": "Bearer "+key})
            self.assertEqual(bline.config(weights)["key_file"], str(bline.key_file(weights)))
            api = SimpleNamespace(config={"llm": bline.config(weights)})
            self.assertEqual(External.authorization(api, "llm"), {"Authorization": "Bearer "+key})

    def test_the_date_step_reads_a_fenced_reply(self):
        self.assertEqual(json_object('```json\n{"date":"2030-04-08"}\n```'), {"date": "2030-04-08"})
        with self.assertRaises(ValueError):
            json_object("不知道")

    def test_two_cards_are_staged_through_the_host(self):
        self.assertIn("XEN_P2P_MODE=host", bline.container_args(2))
        self.assertIn("ZE_AFFINITY_MASK=0,1", bline.container_args(2))
        self.assertNotIn("XEN_P2P_MODE=host", bline.container_args(1))

    def test_launch_settings_become_engine_variables_only_when_set(self):
        self.assertFalse(any("XEN_KV" in part or "XEN_CONTEXT" in part for part in bline.container_args(1)))
        settings = dict(defaults("BLINE"), max_context=262144, kv_pool_tokens=262144, reserve_gib=9)
        args = bline.container_args(1, validate_settings("BLINE", settings))
        for part in ("XEN_CONTEXT=262144", "XEN_KV_POOL_TOKENS=262144", "XEN_RESERVE=9"):
            self.assertIn(part, args)
        for bad in (dict(kv_pool_tokens=262144), dict(vram_cap_gib=4), dict(max_context=1000)):
            with self.assertRaises(InputError):
                validate_settings("BLINE", dict(defaults("BLINE"), **bad))


if __name__ == "__main__":
    unittest.main()
