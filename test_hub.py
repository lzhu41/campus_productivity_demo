import json
import tempfile
import unittest
from pathlib import Path

from container_broker import units as broker_units
from hub import Hub
from monitor import rotate
from provision import CONFIG, units, unit_file


class HubTests(unittest.TestCase):
    def test_deployments_are_validated_and_get_their_own_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            for bad in (("-x", "10.0.0.2", "intel"), ("A", "-oProxyCommand=id", "intel"),
                        ("A", "10.0.0.2", "a;b"), ("A", "10.239.89.51", "intel")):
                with self.assertRaises(ValueError):
                    hub.reserve(*bad)
            first = hub.reserve("358H", "10.0.0.2", "intel")
            with self.assertRaises(ValueError):
                hub.reserve("325", "10.0.0.3", "intel")  # one deployment at a time
            self.assertEqual(hub.platforms(), [])
            hub.finish(first, "就绪")
            second = hub.reserve("325", "10.0.0.3", "intel")
            self.assertEqual((first["port"], second["port"]), (8847, 8848))
            with self.assertRaises(ValueError):
                hub.reserve("other", "10.0.0.2", "intel")
            self.assertEqual(hub.platforms(), [dict(name="358H", port=8847)])
            saved = json.loads((Path(tmp)/"platforms.json").read_text("utf-8"))
            self.assertNotIn("password", json.dumps(saved))
            self.assertEqual(Hub(Path(tmp)).items[1]["state"], "中断，请重新部署")

    def test_the_model_table_decides_what_a_platform_gets(self):
        import model_catalog
        ids = lambda kind, config={}, name="x": [e["id"] for e in model_catalog.selected(config, name, kind)]
        self.assertIn("bline", ids("b70"))
        self.assertNotIn("bline", ids("igpu"))
        self.assertNotIn("llm_9b_int4", ids("b70"))
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            hub.save_table(dict(defaults=dict(igpu=["tts"]), platforms={"A": []}))
            config = model_catalog.load(hub.models)
            self.assertEqual(ids("igpu", config), ["base", "tts"])
            self.assertEqual(ids("igpu", config, "A"), ["base"])
            self.assertEqual(ids("b70", config, "A"), ["base", "llm_vllm"])  # required ones stay
            with self.assertRaises(ValueError):
                hub.save_table(dict(platforms={"A": ["no-such-model"]}))

    def test_an_incomplete_model_folder_is_copied_again(self):
        import model_catalog
        from provision import whole
        parts = {e["id"]: e["parts"][0] for e in model_catalog.ITEMS if e["id"].startswith("qwen3vl")}
        self.assertEqual(whole("/r/models_extra/qwen3vl_embedding", parts["qwen3vl_embedding"]),
                         "/r/models_extra/qwen3vl_embedding/image/1/model.bin")
        self.assertTrue(whole("/r/x", parts["qwen3vl_reranker"]).endswith(".npy"))
        self.assertEqual(whole("/r/x", {}), "/r/x")

    def test_generated_config_and_units(self):
        import tomllib
        config = tomllib.loads(CONFIG)
        self.assertTrue(config["llm"]["url"].startswith("http://127.0.0.1:39127/"))
        commands = units("/home/u/campus_demo")
        self.assertNotIn("--allow-b70", commands["campus-unified-broker"])
        self.assertIn("Restart=always", unit_file(commands["campus-unified"], "/home/u/campus_demo/app"))


class LocalLlmTests(unittest.TestCase):
    def test_a_local_llm_replaces_the_b70_unit(self):
        self.assertIn("B70/llm", broker_units())
        local = broker_units(igpu_llm=True)
        self.assertNotIn("B70/llm", local)
        unit = local["UHD770/llm"]
        self.assertEqual((unit.device, unit.port, unit.folder), ("UHD770", 39127, "llm"))


class OrderTests(unittest.TestCase):
    def test_tags_keep_the_dragged_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Hub(Path(tmp))
            hub.items = [dict(name=n, port=i, state="就绪") for i, n in enumerate("abc")]
            hub.reorder(["c", "a"])
            self.assertEqual([p["name"] for p in Hub(Path(tmp)).platforms()], ["c", "a", "b"])
            for bad in ("abc", ["a", "a"], [1]):
                with self.assertRaises(ValueError):
                    hub.reorder(bad)


class RotationTests(unittest.TestCase):
    def test_sample_file_is_rotated_past_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"host.jsonl"
            log = path.open("a", encoding="utf-8")
            log.write("x"*10)
            log = rotate(log, path, 100)
            self.assertFalse(path.with_name("host.jsonl.1").exists())
            log.write("x"*100)
            log = rotate(log, path, 100)
            log.close()
            self.assertEqual((path.stat().st_size, path.with_name("host.jsonl.1").stat().st_size), (0, 110))


if __name__ == "__main__":
    unittest.main()
