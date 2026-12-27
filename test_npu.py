import unittest
from types import SimpleNamespace

import npu
from deployment_config import validate_settings


class Tokenizer:
    def encode(self, text, pair=None):
        ids = [101]+[5]*len(text)+[102]
        return SimpleNamespace(ids=ids, type_ids=[0]*len(ids))

    def token_to_id(self, token):
        return 1 if token == "<pad>" else None


class NpuTests(unittest.TestCase):
    def test_every_input_has_one_fixed_length(self):
        short = npu.encode(Tokenizer(), "abc")
        self.assertEqual(short["input_ids"].shape, (1, npu.LENGTH))
        self.assertEqual(int(short["attention_mask"].sum()), 5)
        self.assertEqual(int(short["input_ids"][0, -1]), 1)
        long = npu.encode(Tokenizer(), "a"*600)
        self.assertEqual(long["input_ids"].shape, (1, npu.LENGTH))
        self.assertEqual(int(long["input_ids"][0, -1]), 102)

    def test_an_npu_service_takes_no_settings(self):
        self.assertEqual(validate_settings("NPU", {}), {})


if __name__ == "__main__":
    unittest.main()
