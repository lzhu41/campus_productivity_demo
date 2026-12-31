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
        self.assertTrue(extra_models.valid("vl_rerank", [picture, [picture]]))
        self.assertFalse(extra_models.valid("vl_rerank", [dict(path="b"), ["words"]]))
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

    def test_a_query_picture_and_a_document_picture(self):
        pad = [qwen_vl.IMAGE_PAD]*qwen_vl.TOKENS
        ids = [1, 2]+pad+[3, 4]+pad+[5]
        second = 2+qwen_vl.TOKENS+2
        where, first = qwen_vl.positions(ids, qwen_vl.PAIR_LENGTH)
        self.assertEqual((where.shape, first, qwen_vl.starts(ids)), ((3, 1, qwen_vl.PAIR_LENGTH), 2, [2, second]))
        # words go on after a picture from its longer side; the second picture has a grid of its own
        self.assertEqual(where[:, 0, second-1].tolist(), [23, 23, 23])
        self.assertEqual(where[:, 0, second+21].tolist(), [24, 25, 25])
        self.assertEqual(where[:, 0, second+qwen_vl.TOKENS].tolist(), [44, 44, 44])
        table = np.broadcast_to(np.float16(0), (qwen_vl.IMAGE_PAD+1, qwen_vl.HIDDEN))
        seen = [np.full((4, qwen_vl.TOKENS, qwen_vl.HIDDEN), n, np.float32) for n in (1, 2)]
        embeds, _, deep, last = qwen_vl.rerank_inputs(ids, table, *seen)
        self.assertEqual((embeds.shape, deep.shape, last.tolist()),
                         ((1, qwen_vl.PAIR_LENGTH, qwen_vl.HIDDEN), (3, qwen_vl.PAIR_LENGTH, qwen_vl.HIDDEN), [len(ids)-1]))
        self.assertEqual([float(embeds[0, i, 0]) for i in (2, second, second-1)], [1, 2, 0])
        self.assertEqual([float(deep[0, i, 0]) for i in (2, second, second-1)], [1, 2, 0])
        self.assertEqual(qwen_vl.rerank_inputs([1]+pad, table, seen[0])[0].shape[1], qwen_vl.RERANK_LENGTH)

    def test_the_runtime_reranker_compares_a_picture_with_a_picture(self):
        import sys
        import tempfile
        from pathlib import Path
        runs = []

        class Graph:
            def __init__(self, name):
                self.name, self.inputs = name, []

            def reshape(self, shapes):
                self.name = "pair"

        class Compiled:
            def __init__(self, graph):
                self.name = graph.name

            def __call__(self, values):
                if self.name == "vision":
                    return [np.zeros((4, qwen_vl.TOKENS, qwen_vl.HIDDEN), np.float32)]
                runs.append(self.name)
                return [np.zeros((1, 1))]

        core = mock.Mock()
        core.read_model.side_effect = lambda path: Graph(Path(path).parts[-3])
        core.compile_model.side_effect = lambda graph, *a: Compiled(
            Graph(Path(graph).parts[-3]) if isinstance(graph, str) else graph)
        tokens = mock.Mock()
        tokens.Tokenizer.from_file.return_value.encode.side_effect = lambda prompt, **k: mock.Mock(
            ids=[1]+[qwen_vl.IMAGE_PAD]*qwen_vl.TOKENS*prompt.count(qwen_vl.PLACE)+[2])
        picture = dict(image=base64.b64encode(cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1]).decode())
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, openvino=mock.Mock(Core=lambda: core), tokenizers=tokens), \
                mock.patch.object(qwen_vl, "takes_pictures", lambda *a: True), \
                mock.patch.object(np, "load", lambda *a, **k: np.broadcast_to(np.float16(0), (qwen_vl.IMAGE_PAD+1, qwen_vl.HIDDEN))):
            rank = extra_models.load(Path(tmp), "CPU", "vl_rerank")
            rank("words", [picture, "words"])
            self.assertEqual(runs, ["image", "text"])
            runs.clear()
            self.assertEqual(len(rank(picture, [picture, picture])), 2)
        self.assertEqual(runs, ["pair", "pair"])
        self.assertEqual(sum(c.args[0].__class__ is Graph for c in core.compile_model.call_args_list), 1)

    def test_long_words_are_cut_and_the_picture_is_kept(self):
        ids = [1]*100+[9]+[qwen_vl.IMAGE_PAD]*qwen_vl.TOKENS+[8]+[2]*200+[5]*5
        short = qwen_vl.shorten(ids, qwen_vl.RERANK_LENGTH)
        self.assertEqual(len(short), qwen_vl.RERANK_LENGTH)
        self.assertEqual(short.count(qwen_vl.IMAGE_PAD), qwen_vl.TOKENS)
        self.assertEqual(short[-5:], [5]*5)


if __name__ == "__main__":
    unittest.main()
