import unittest

import vram
from ingest import InputError


class VideoMemoryTests(unittest.TestCase):
    def test_small_model_needs_its_share_and_a_reserve(self):
        vram.small("doc", (29.1, 34.2))
        for key, memory in (("vl_rerank", (32.0, 34.2)), ("doc", (33.0, 34.2)), ("doc", None)):
            with self.assertRaises(InputError):
                vram.small(key, memory)

    def test_numbers_are_shown_by_their_size(self):
        shown = [vram.num(v) for v in (0, .244, .996, 8.134, 9.96, 65.07, 245.739, 12345.6)]
        self.assertEqual(shown, ["0.0", "0.24", "1.0", "8.1", "10", "65", "246", "12,346"])

    def test_large_model_needs_its_fraction_free(self):
        vram.large(.88, (.3, 34.2))
        vram.large(.88, None)
        with self.assertRaises(InputError):
            vram.large(.88, (5.0, 34.2))
        vram.large(.75, (5.0, 34.2))


if __name__ == "__main__":
    unittest.main()
