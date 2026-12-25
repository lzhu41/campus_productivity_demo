import unittest

import vram
from ingest import InputError


class VideoMemoryTests(unittest.TestCase):
    def test_small_model_needs_its_share_and_a_reserve(self):
        vram.small("doc", (29.1, 34.2))
        for key, memory in (("vl_rerank", (32.0, 34.2)), ("doc", (33.0, 34.2)), ("doc", None)):
            with self.assertRaises(InputError):
                vram.small(key, memory)

    def test_large_model_needs_its_fraction_free(self):
        vram.large(.88, (.3, 34.2))
        vram.large(.88, None)
        with self.assertRaises(InputError):
            vram.large(.88, (5.0, 34.2))
        vram.large(.75, (5.0, 34.2))


if __name__ == "__main__":
    unittest.main()
