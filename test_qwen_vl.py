import base64
import unittest
from unittest import mock

import extra_models
import qwen_vl

try:
    import cv2
    import numpy as np
except ImportError:
    np = None


class PictureTest(unittest.TestCase):
    def test_folders_without_picture_graphs_read_words_only(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            for graph in ("vision", "image"):
                (folder/graph/"1").mkdir(parents=True)
                for name in ("model.xml", "model.bin"):
                    (folder/graph/"1"/name).write_bytes(b"x")
            self.assertTrue(qwen_vl.takes_pictures(folder, "vl_embedding"))
            self.assertFalse(qwen_vl.takes_pictures(folder, "vl_rerank"))  # needs the token table too
            (folder/"embed_tokens_fp16.npy").write_bytes(b"x")
            self.assertTrue(qwen_vl.takes_pictures(folder, "vl_rerank"))
            (folder/"image/1/model.bin").unlink()
            self.assertFalse(qwen_vl.takes_pictures(folder, "vl_embedding"))

    def test_the_self_test_sends_a_picture(self):
        for kind in ("vl_embedding", "vl_rerank"):
            args, _ = extra_models.sample(kind)
            self.assertTrue(any(isinstance(x, dict) and x.get("image") for x in args[-1]), kind)
            args, _ = extra_models.sample(kind, pictures=False)  # the NPU warmup
            self.assertFalse(any(isinstance(x, dict) for x in args[-1]), kind)


class InputTest(unittest.TestCase):
    def test_pictures_are_accepted_beside_words(self):
        picture = dict(image="aGk=")
        self.assertTrue(extra_models.valid("vl_embedding", [["words", picture]]))
        self.assertTrue(extra_models.valid("vl_rerank", ["query", [picture, "words"]]))
        self.assertFalse(extra_models.valid("vl_rerank", [picture, ["words"]]))
        self.assertFalse(extra_models.valid("vl_embedding", [[dict(image="a", path="b")]]))


@unittest.skipIf(np is None, "needs numpy and OpenCV")
class GraphInputTest(unittest.TestCase):
    def test_patches_and_positions(self):
        data = base64.b64encode(cv2.imencode(".png", np.full((200, 100, 3), 255, np.uint8))[1]).decode()
        patches = qwen_vl.pixels(data)
        self.assertEqual(patches.shape, (1200, 1536))
        self.assertTrue(np.allclose(patches, 1))
        ids = [1, 2]+[qwen_vl.IMAGE_PAD]*qwen_vl.TOKENS+[3]
        where, first = qwen_vl.positions(ids, qwen_vl.EMBED_LENGTH)
        self.assertEqual((where.shape, first), ((3, 1, qwen_vl.EMBED_LENGTH), 2))
        self.assertEqual(where[:, 0, 2+21].tolist(), [2, 3, 3])
        self.assertEqual(where[:, 0, 2+qwen_vl.TOKENS].tolist(), [22, 22, 22])

    def test_long_words_are_cut_and_the_picture_is_kept(self):
        ids = [1]*100+[9]+[qwen_vl.IMAGE_PAD]*qwen_vl.TOKENS+[8]+[2]*200+[5]*5
        short = qwen_vl.shorten(ids, qwen_vl.RERANK_LENGTH)
        self.assertEqual(len(short), qwen_vl.RERANK_LENGTH)
        self.assertEqual(short.count(qwen_vl.IMAGE_PAD), qwen_vl.TOKENS)
        self.assertEqual(short[-5:], [5]*5)


if __name__ == "__main__":
    unittest.main()
