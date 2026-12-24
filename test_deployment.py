import unittest
from argparse import Namespace
from unittest.mock import patch

from catalog import Catalog
from deployment_config import VLLM, validate_settings
from ingest import InputError
from readiness import Services
from workbench import profile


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
