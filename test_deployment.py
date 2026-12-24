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

    def test_qualified_combination_with_explicit_alternatives(self):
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
                for prefix, inc in (("", 0), ("owned:", 200)):
                    route = dict(catalog.baseline, doc=prefix+device, query_embedding=prefix+device)
                    frozen, _ = catalog.select(route, {})
                    self.assertEqual(frozen["doc"]["url"], frozen["query"]["url"])
                    self.assertIn(f":{port+inc}/", frozen["query"]["url"])
                    self.assertEqual(services.resolve("doc", route["doc"]),
                                     services.resolve("query_embedding", route["query_embedding"]))
                for prefix, inc in (("legacy:", 1), ("extra:", 201)):
                    frozen, _ = catalog.select(dict(catalog.baseline, query_embedding=prefix+device), {})
                    self.assertIn(f":{port+inc}/", frozen["query"]["url"])
            frozen, _ = catalog.select(dict(catalog.baseline, doc="UHD770"), {})
            self.assertIn(":39121/", frozen["query"]["url"])
            rows = services.logical({i: ("stopped", None) for i in services.items}, False)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(len(r["instances"]) == 4 for r in rows))
            (root/"query"/"openvino_model.bin").write_bytes(b"different")
            self.assertNotIn("CPU", Catalog(args, cfg, profile("extract", cfg, root)).combined)


class DeploymentTests(unittest.TestCase):
    def test_b70_settings(self):
        self.assertEqual(validate_settings("B70", VLLM), VLLM)
        self.assertEqual(validate_settings("UHD770", {}), {})
        for patch_fields in ({"gpu_memory_utilization": float("nan")}, {"max_model_len": 65536},
                             {"gpu_memory_utilization": 0.95}, {"max_num_seqs": True},
                             {"max_num_seqs": 5}, {"mtp": True}, {"num_speculative_tokens": 1},
                             {"image": "other"}, {"url": "http://example.invalid"}):
            with self.assertRaises(InputError):
                validate_settings("B70", dict(VLLM, **patch_fields))
        with self.assertRaises(InputError):
            validate_settings("UHD770", {"cpus": [1]})

    def test_owned_services_are_explicit_and_do_not_change_external_routes(self):
        args = Namespace(mode="external", weights=None, uhd_port_offset=None,
                         ir_root=None, vl_root=None, broker_socket="fixture")
        config = {key: dict(model=key, url=f"http://127.0.0.1:{39121+i}/v3/embeddings")
                  for i, key in enumerate(("doc", "query", "rerank", "asr"))}
        config.update(ocr=dict(model="PP-OCRv5", det="", rec=""),
                      llm=dict(model="Qwen3.6-35B-A3B-AWQ", url="http://127.0.0.1:39127/v1/chat/completions"))
        catalog = Catalog(args, config, profile("external", config))
        managed = dict(catalog.baseline, doc="owned:CPU")
        cfg, _ = catalog.select(managed, {})
        self.assertEqual(cfg["doc"]["url"], "http://127.0.0.1:39321/v3/embeddings")
        self.assertEqual(config["doc"]["url"], "http://127.0.0.1:39121/v3/embeddings")
        services = Services(catalog)
        self.assertEqual(services.plan(managed, "build", "text"), (("managed/CPU/doc",), []))
        with self.assertRaises(InputError):
            catalog.select(dict(managed, answer="owned:B70"), {})
        llm = dict(managed, plan="owned:B70", terms="owned:B70", answer="owned:B70")
        cfg, _ = catalog.select(llm, {})
        self.assertEqual(cfg["llm"]["url"], "http://127.0.0.1:39327/v1/chat/completions")

    def test_unverified_managed_listener_is_not_probed(self):
        import asyncio
        try:
            import httpx
        except ImportError:
            self.skipTest("requires external HTTP client")
        args = Namespace(mode="demo", weights=None, uhd_port_offset=None,
                         ir_root=None, vl_root=None, broker_socket="fixture")
        services = Services(Catalog(args, {}, profile("demo", {})))
        services.owned["owned"] = "CPU/doc"
        with patch.object(services.broker, "request", return_value={"items": {}}), \
                patch.object(httpx.AsyncClient, "get", side_effect=AssertionError):
            self.assertEqual(asyncio.run(services.observe(("owned",))), {"owned": ("fault", None)})
