import tempfile
import unittest

import tts
from ingest import InputError


class SpeechTests(unittest.TestCase):
    def test_refuses_empty_and_long_text_before_anything_runs(self):
        with tempfile.TemporaryDirectory() as root:
            for text in ("", "   ", "字"*201, None):
                with self.assertRaises(InputError):
                    tts.speak(root, text)

    def test_says_so_when_the_engine_is_not_installed(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(InputError, "未安装"):
                tts.speak(root, "你好")


if __name__ == "__main__":
    unittest.main()
