import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from argparse import Namespace
from unittest.mock import patch

from catalog import Catalog
from deployment_config import VLLM, validate_settings
from ingest import InputError
from readiness import Services
from workbench import profile
from services import External


class EmbeddingTests(unittest.IsolatedAsyncioTestCase):
    async def test_role_prefix_and_batch_order(self):
        api = External(dict(doc={"model": "bge"}, query={"model": "bge", "prefix": "Q:"}), None)
        requests = []

        async def record(role, **payload):
            requests.append((role, payload["input"]))
            return {"data": [{"index": i, "embedding": [i]} for i in reversed(range(len(payload["input"])))]}

        api.post = record
        self.assertEqual(await api.embed("doc", ["a", "b"]), [[0], [1]])
        await api.embed("query", ["a", "Q:b", "Q:Q:c"])
        self.assertEqual(requests, [("doc", ["a", "b"]), ("query", ["Q:a", "Q:b", "Q:c"])])

    def test_qualified_combination_is_one_service(self):
        with TemporaryDirectory() as tmp, patch("catalog.check", return_value={}), \
                patch.object(Catalog, "discover_ocr"):
            root = Path(tmp)
            for base in (root, root/"uhd"):
                for folder in ("embedding", "query"):
                    directory = base/folder
                    directory.mkdir(parents=True)
                    (directory/"graph.pbtxt").write_text("normalize_embeddings: true")
                    for file in ("openvino_model.bin", "openvino_tokenizer.bin", "openvino_model.xml"):
                        (directory/file).write_bytes(b"fixture")
            args = Namespace(mode="extract", weights=root, uhd_port_offset=100,
                             ir_root=None, vl_root=None, broker_socket="fixture")
            cfg = {k: dict(model="bge-large-zh-v1.5", url=f"http://127.0.0.1:{39121+i}/v3/embeddings")
                   for i, k in enumerate(("doc", "query"))}
            cfg.update(ocr={}, rerank={}, asr={})
            cfg["query"]["prefix"] = "Q:"
            catalog = Catalog(args, cfg, profile("extract", cfg, root))
            services = Services(catalog)
            for device, port in (("CPU", 39121), ("UHD770", 39221)):
                route = dict(catalog.baseline, doc=device, query_embedding=device)
                frozen, _ = catalog.select(route, {})
                self.assertEqual(frozen["doc"]["url"], frozen["query"]["url"])
                self.assertIn(f":{port}/", frozen["query"]["url"])
                self.assertEqual(services.resolve("doc", device), services.resolve("query_embedding", device))
            frozen, _ = catalog.select(dict(catalog.baseline, doc="UHD770"), {})
            self.assertIn(":39121/", frozen["query"]["url"])
            rows = services.rows({i: ("stopped", None) for i in services.items})
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["device"] for r in rows}, {"CPU", "UHD770"})
            self.assertEqual(services.managed, {f"{d}/OVMS/embedding": f"{d}/doc" for d in ("CPU", "UHD770")})
            (root/"query"/"openvino_model.bin").write_bytes(b"different")
            self.assertNotIn("CPU", Catalog(args, cfg, profile("extract", cfg, root)).combined)

    def test_small_models_get_the_card_and_the_large_model_keeps_its_endpoint(self):
        with TemporaryDirectory() as tmp, patch("catalog.check", return_value={}), \
                patch("catalog.has_card", return_value=True), patch.object(Catalog, "discover_ocr"):
            root = Path(tmp)
            for base in (root, root/"uhd"):
                (base/"rerank").mkdir(parents=True)
                (base/"rerank"/"openvino_model.bin").write_bytes(b"fixture")
            args = Namespace(mode="external", weights=root, uhd_port_offset=100,
                             ir_root=None, vl_root=None, broker_socket="fixture")
            cfg = {k: {} for k in ("doc", "query", "asr", "ocr")}
            cfg["rerank"] = dict(model="bge-reranker-large", url="http://127.0.0.1:39123/v3/rerank")
            cfg["llm"] = dict(model="Qwen3.6-35B-A3B-AWQ", url="http://127.0.0.1:39127/v1/chat/completions")
            catalog = Catalog(args, cfg, profile("external", cfg, root))
            self.assertEqual(catalog.remote["rerank"], ["CPU", "UHD770", "B70"])
            self.assertEqual(catalog.remote["answer"], ["B70"])
            frozen, meta = catalog.select(dict(catalog.baseline, rerank="B70"), {})
            self.assertIn(":39323/", frozen["rerank"]["url"])
            self.assertIn(":39127/", frozen["llm"]["url"])
            self.assertEqual(meta["rerank"][-1], "Intel Arc Pro B70")
            services = Services(catalog)
            self.assertEqual(services.managed["B70/OVMS/rerank"], "B70/rerank")
            self.assertEqual(services.managed["B70/vLLM"], "B70/llm")
            self.assertEqual(services.device("B70/OVMS/rerank"), "CARD")
            self.assertEqual(services.device("B70/vLLM"), "B70")
            # an exited container: the broker's word reaches the page, which then offers a start
            services.broker_state["B70/rerank"] = dict(state="fault", exited=True, enabled=True,
                                                       reason="容器已退出", settings={"card": 0})
            shown = services.public("B70/OVMS/rerank", ("fault", None))
            self.assertEqual((shown["state"], shown["managed"], shown["exited"]), ("fault", True, True))
            self.assertFalse(services.public("B70/vLLM", ("stopped", None))["exited"])


class DeploymentTests(unittest.TestCase):
    def test_b70_settings(self):
        self.assertEqual(validate_settings("B70", VLLM), VLLM)
        self.assertEqual(validate_settings("UHD770", {}), {})
        for length in (1024, 24*1024, 262144):
            self.assertEqual(validate_settings("B70", dict(VLLM, max_model_len=length))["max_model_len"], length)
        for patch_fields in ({"gpu_memory_utilization": float("nan")}, {"max_model_len": 1500}, {"max_model_len": 263168}, {"max_model_len": 0},
                             {"gpu_memory_utilization": 0.95}, {"max_num_seqs": True},
                             {"max_num_seqs": 5}, {"mtp": True}, {"num_speculative_tokens": 1},
                             {"image": "other"}, {"url": "http://example.invalid"}):
            with self.assertRaises(InputError):
                validate_settings("B70", dict(VLLM, **patch_fields))
        with self.assertRaises(InputError):
            validate_settings("UHD770", {"cpus": [1]})
        self.assertEqual(validate_settings("CARD", {"card": 1}), {"card": 1})
        for bad in ({}, {"card": -1}, {"card": 8}, {"card": True}, {"card": 0, "x": 1}):
            with self.assertRaises(InputError):
                validate_settings("CARD", bad)

    def test_broker_verdict_gates_managed_services(self):
        import asyncio
        try:
            import httpx
        except ImportError:
            self.skipTest("requires external HTTP client")
        args = Namespace(mode="demo", weights=None, uhd_port_offset=None,
                         ir_root=None, vl_root=None, broker_socket="fixture")
        services = Services(Catalog(args, {}, profile("demo", {})))
        services.managed["managed"] = "CPU/doc"
        reply = {"items": {"CPU/doc": dict(state="stopped", foreign=False)}}
        with patch.object(services.broker, "request", return_value=reply), \
                patch.object(httpx.AsyncClient, "get", side_effect=AssertionError):
            self.assertEqual(asyncio.run(services.observe(("managed",))), {"managed": ("stopped", None)})
