import asyncio
import errno
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import library
import library_store
import metrics_export
from ingest import InputError

VISION = bool(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"))
POPPLER = bool(shutil.which("prlimit") and shutil.which("pdfimages"))
SIGNATURE = dict(det="d", rec="r", doc="e", image="s")


def vector(text):
    """Deterministic stand-in: one axis per keyword."""
    return [float(word in text) for word in ("护目镜", "图书馆", "自行车")] + [0.1]


class Images:
    async def infer(self, texts, images):
        return {"text": [[1.0, 0.0] for _ in texts], "image": [[0.6, 0.8] for _ in images]}


class Api:
    config = {"ocr": {}}

    def __init__(self):
        self.native = {"siglip": Images()}
        self.embedded = 0

    async def embed(self, role, texts):
        if texts == [library.WARMUP]:
            return [vector(texts[0])]
        self.embedded += len(texts)
        return [vector(t) for t in texts]


class Folders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.data = self.root/"datasets"
        (self.data/"a"/"deep").mkdir(parents=True)
        (self.data/"b").mkdir()
        (self.data/"a"/"one.md").write_text("进入实验室必须佩戴护目镜", "utf-8")
        (self.data/"a"/"deep"/"two.txt").write_text("图书馆开放时间", "utf-8")
        (self.data/"b"/"three.md").write_text("自行车停在车棚", "utf-8")
        (self.data/"b"/"slides.pptx").write_bytes(b"x")
        (self.data/"b"/"empty.txt").write_bytes(b"")
        (self.data/".hidden").mkdir()
        (self.data/".hidden"/"no.txt").write_text("secret", "utf-8")

    def test_listing_and_selection(self):
        rows = {r["id"]: r for r in library.folders(self.data)}
        self.assertEqual((rows["datasets"]["text"], rows["datasets"]["unusable"]), (3, 1))
        self.assertEqual(rows["datasets/a"]["text"], 2)
        self.assertEqual(rows["datasets/b"]["other"], 1)
        self.assertNotIn("datasets/.hidden", rows)
        # an empty or oversized file is not offered as one a build takes
        (self.data/"b"/"blank.pdf").write_bytes(b"")
        with (self.data/"b"/"huge.pdf").open("wb") as out:
            out.truncate(library.MAX_BYTES+1)
        row = {r["id"]: r for r in library.folders(self.data)}["datasets/b"]
        self.assertEqual((row["pdf"], row["unusable"]), (0, 3))
        (self.data/"b"/"blank.pdf").unlink()
        (self.data/"b"/"huge.pdf").unlink()
        files, skipped = library.scan(self.data, ["datasets/a", "datasets/b", "datasets/a/deep"])
        self.assertEqual(len(files), 3)
        self.assertEqual({r["file"] for r in skipped}, {"datasets/b/slides.pptx", "datasets/b/empty.txt"})

    def test_only_listed_folders_can_be_named(self):
        for bad in ("/etc", "datasets/../..", "datasets/.hidden", "datasets//a", "other", 1, "datasets\\a"):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                library.resolve(self.data, bad)
        for bad in ("..", "a/b", ".", "", "x.", "a"*41, None):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                library.Library(self.root, bad)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class Build(Folders):
    def build(self, api, dirs=("datasets",), signature=SIGNATURE, cancel=None, progress=None, reuse=True,
              workers=None, pipeline="textpdf", measure=None):
        files, skipped = library.scan(self.data, list(dirs))
        target = library.Library(self.root/"libraries", "demo")
        progress = {} if progress is None else progress

        async def healthy():
            pass
        status = asyncio.run(target.build(files, skipped, list(dirs), signature, api, "siglip",
                                          progress, cancel or threading.Event(), healthy, reuse,
                                          dict(doc="e · INT8", doc_model=["e", "INT8"]), self.root/"runs.jsonl",
                                          workers, None, pipeline, measure))
        return status, target, progress

    def test_incremental_search_and_delete(self):
        api = Api()
        status, target, progress = self.build(api)
        self.assertEqual((status, progress["done"], progress["chunks"], progress["reused"]), ("done", 3, 3, 0))
        chunks, matrix, pictures, images = target.load()
        best = library.nearest(chunks, matrix, vector("图书馆"), 2)[0]
        self.assertEqual(best["file"], "datasets/a/deep/two.txt")
        self.assertEqual((pictures, images), ([], None))
        with self.assertRaises(InputError):
            library.nearest(chunks, matrix, [1.0, 0.0], 1)

        api = Api()
        (self.data/"b"/"three.md").write_text("自行车停在南侧车棚", "utf-8")
        (self.data/"a"/"one.md").unlink()
        status, target, progress = self.build(api)
        self.assertEqual((progress["total"], progress["reused"], api.embedded), (2, 1, 1))
        self.assertEqual(len(list((target.path/"cache").glob("*.json"))), 2)

        api = Api()
        self.build(api, signature=dict(SIGNATURE, doc="other"))
        self.assertEqual(api.embedded, 2)
        rows = library.libraries(self.root/"libraries")
        self.assertEqual((rows[0]["name"], rows[0]["files"], rows[0]["complete"]), ("demo", 2, True))
        api = Api()
        _, _, progress = self.build(api, signature=dict(SIGNATURE, doc="other"), reuse=False)
        self.assertEqual((progress["reused"], api.embedded), (0, 2), "a full build redoes everything")
        stages = {row["key"]: row["count"] for row in progress["stages"]}
        self.assertEqual((stages["parse"], stages["doc"], stages["save"]), (2, 2, 2))
        records = library.runs(self.root/"runs.jsonl")
        self.assertEqual({k: (v["files"], v["chunks"]) for k, v in records[0]["kinds"].items()}, {"text": (2, 2)})
        self.assertEqual((len(records), records[0]["status"], records[0]["models"]), (4, "done", {"doc": "e · INT8"}))
        library.delete(self.root/"libraries", "demo")
        self.assertEqual(library.libraries(self.root/"libraries"), [])

    def test_parallel_runs_stages_side_by_side_with_the_same_result(self):
        for n in range(8):
            (self.data/"b"/f"more{n}.md").write_text(f"图书馆 {n}", "utf-8")

        class Slow(Api):
            running = peak = 0

            async def embed(self, role, texts):
                Slow.running += 1
                Slow.peak = max(Slow.peak, Slow.running)
                await asyncio.sleep(0.02)
                Slow.running -= 1
                return await super().embed(role, texts)
        workers = dict(ocr=4, doc=2, image=2)
        status, target, progress = self.build(Slow(), workers=workers)
        self.assertEqual((status, progress["done"], Slow.peak), ("done", 11, 2), "the doc stage is bounded")
        parallel = target.load()[0]
        doc = next(row for row in progress["stages"] if row["key"] == "doc")
        self.assertGreater(doc["ms"], doc["busy_ms"]*1.5, "cumulative time overlaps, busy time does not")
        self.build(Api(), reuse=False)
        self.assertEqual(target.load()[0], parallel, "serial and parallel build the same library")
        newest, older = library.runs(self.root/"runs.jsonl")[:2]
        self.assertEqual((newest["mode"], older["mode"], older["workers"]), ("serial", "parallel", workers))

    @unittest.skipUnless(VISION, "OpenCV required")
    def test_multimodal_pipeline_searches_text_and_pictures_together(self):
        import cv2
        import numpy as np
        for name, shade in (("red.png", 40), ("blue.png", 200)):
            cv2.imwrite(str(self.data/"b"/name), np.full((300, 400, 3), shade, np.uint8))

        class Embed:
            async def infer(self, inputs):
                return [vector(i) if isinstance(i, str) else [0.0, 0.0, 0.0, 1.0] for i in inputs]

        class Rerank:
            async def infer(self, query, docs):
                order = sorted(range(len(docs)), key=lambda i: isinstance(docs[i], str))  # pictures first
                return [(i, 1-n/10) for n, i in enumerate(order)]

        class Multimodal(Api):
            def __init__(self):
                super().__init__()
                self.native.update({library.VL_EMBED: Embed(), library.VL_RERANK: Rerank()})

            async def embed(self, role, texts):
                raise AssertionError("the text model takes no part")
        def read_text(*a):
            raise AssertionError("picture files are not read by OCR")
        with mock.patch("library.read_text", read_text):
            status, target, progress = self.build(Multimodal(), ["datasets/b"], pipeline="multimodal",
                                                  signature=dict(det="d", rec="r", vllm_vl_embedding="v", image="s"))
        self.assertEqual((status, progress["images"], progress["chunks"], progress["failed"]), ("done", 2, 1, []))
        stages = {row["key"]: row["count"] for row in progress["stages"]}
        self.assertEqual((stages["doc"], stages["vlimage"], stages["image"]), (1, 2, 2))
        self.assertEqual(target.vl_vectors().shape, (2, 4))
        self.assertEqual(len(list((target.path/"thumbs").glob("*.full.jpg"))), 2)
        self.assertEqual(target.manifest()["doc_model"], ["e", "INT8"])

        both = {library.VL_EMBED, library.VL_RERANK, "image"}
        found, ms = asyncio.run(library.multimodal_search(Multimodal(), target, "自行车", None, "siglip", both))
        self.assertEqual([r["kind"] for r in found], ["picture", "picture", "text"])
        self.assertEqual((list(found[0]["routes"]), set(ms)), (["VL"], {"vl", "rerank"}))
        found, ms = asyncio.run(library.multimodal_search(Multimodal(), target, None, "aGk=", "siglip", both))
        self.assertEqual([list(r["routes"]) for r in found], [["VL", "SigLIP2"]]*2, "both routes, each picture once")
        self.assertEqual(set(ms), {"vl", "image", "rerank"})
        found, _ = asyncio.run(library.multimodal_search(Multimodal(), target, None, "aGk=", "siglip", {"image"}))
        self.assertEqual([list(r["routes"]) for r in found], [["SigLIP2"]]*2)

    def test_multimodal_library_brings_its_models_to_the_online_chain(self):
        import types
        import readiness
        import services as chain
        import vllm_pooling
        import web
        session = types.SimpleNamespace(index_pipelines={"m": "multimodal", "t": "text"})
        catalog = types.SimpleNamespace(extra={
            "B70/vLLM/vl_embedding": dict(key="vllm_vl_embedding", profile=["E", "BF16"]),
            "B70/vLLM/vl_rerank": dict(key="vllm_vl_rerank", profile=["R", "BF16"]),
            "vl_embedding:CPU": dict(key="vl_embedding", profile=["E", "INT8"], pictures=True),
            "vl_rerank:CPU": dict(key="vl_rerank", profile=["R", "INT8"])}, native={}, ovms={})
        metadata = dict(query_embedding=["bge", "INT8"], rerank=["bge-r", "INT8"])
        self.assertEqual(web.follow_library(catalog, session, "ask", "t", metadata), {})
        self.assertEqual(web.follow_library(catalog, session, "build", None, metadata), {})
        card = {"vllm_vl_embedding": "B70/vLLM/vl_embedding", "vllm_vl_rerank": "B70/vLLM/vl_rerank"}
        # a question and a benchmark want both models named: no default stands in
        for kind in ("ask", "bench"):
            for chosen in (None, {}, {"vllm_vl_embedding": card["vllm_vl_embedding"]}):
                with self.subTest(kind=kind, chosen=chosen), self.assertRaisesRegex(InputError, "请在 02 选择"):
                    web.follow_library(catalog, session, kind, "m", dict(metadata), chosen)
        fixed = web.follow_library(catalog, session, "ask", "m", metadata, card)
        self.assertEqual((metadata["query_embedding"], metadata["rerank"]), (["E", "BF16"], ["R", "BF16"]))
        with self.assertRaises(InputError):
            web.follow_library(types.SimpleNamespace(extra={}), session, "ask", "m", metadata, card)
        # what 01 picked wins, and a model that reads only words is refused
        picked = {"vllm_vl_embedding": "vl_embedding:CPU", "vllm_vl_rerank": "B70/vLLM/vl_rerank"}
        self.assertEqual(web.follow_library(catalog, session, "ask", "m", dict(metadata), picked), picked)
        with self.assertRaises(InputError):
            web.multimodal_idents(catalog, {"vllm_vl_embedding": "vl_embedding:CPU",
                                            "vllm_vl_rerank": "vl_rerank:CPU"})
        with self.assertRaises(InputError):
            web.multimodal_idents(catalog, {"vllm_vl_embedding": "B70/vLLM/vl_embedding"})
        # a build only embeds: it asks for no reranker, picked or not
        only = ("vllm_vl_embedding",)
        self.assertEqual(web.multimodal_idents(catalog, {only[0]: "vl_embedding:CPU"}, only),
                         {only[0]: "vl_embedding:CPU"})
        self.assertEqual(web.multimodal_idents(catalog, picked, only), picked)
        with self.assertRaises(InputError):
            web.multimodal_idents(catalog, None, only)

        services = readiness.Services.__new__(readiness.Services)
        services.items = dict.fromkeys(fixed.values())
        services.catalog = catalog
        services.resolve = lambda key, choice: choice
        catalog.options = {key: {"CPU": dict(model=True)} for key in readiness.ROUTE_KEYS["ask"]}
        services.items.update({"CPU": None})
        ids, unsupported = services.plan({key: "CPU" for key in readiness.ROUTE_KEYS["ask"]}, "ask", "text", fixed)
        self.assertEqual((set(ids), unsupported), ({"CPU", *fixed.values()}, []))

        catalog.args = types.SimpleNamespace(weights=None)
        api = chain.External({"doc": {"model": "m"}, "query": {"model": "m", "prefix": "BGE: "}}, None)
        services.bind(api, fixed, tuple(fixed.values()))
        self.assertEqual(api.model, vllm_pooling.MODELS[vllm_pooling.VL_EMBED][0])
        self.assertIs(api.native["query"], api.native[vllm_pooling.VL_EMBED])
        self.assertIs(api.native["rerank"], api.native[vllm_pooling.VL_RERANK])
        self.assertEqual(api.config["query"]["prefix"], "", "the BGE instruction is not for this model")
        # the Runtime versions picked in 01 stand in the same way
        runtime = {"vllm_vl_embedding": "vl_embedding:CPU", "vllm_vl_rerank": "vl_rerank:CPU"}
        catalog.native = dict.fromkeys(runtime.values())
        services.pool = types.SimpleNamespace(bind=lambda api, key, ident: api.native.__setitem__(key, ident))
        api = chain.External({"doc": {"model": "m"}, "query": {"model": "m", "prefix": "BGE: "}}, None)
        services.bind(api, runtime, tuple(runtime.values()))
        self.assertEqual((api.native["query"], api.native["rerank"]), ("vl_embedding:CPU", "vl_rerank:CPU"))
        self.assertEqual(api.config["query"]["prefix"], "")

    def test_multimodal_models_take_text_and_pictures(self):
        import vllm_pooling
        sent = []

        class Reply:
            def __init__(self, data):
                self.data = data

            def raise_for_status(self):
                return self

            def json(self):
                return self.data

        class Client:
            async def post(self, url, json, timeout):
                sent.append(json)
                if "documents" in json:
                    return Reply(dict(results=[dict(index=1, relevance_score=0.9), dict(index=0, relevance_score=0.1)]))
                return Reply(dict(data=[dict(embedding=[1.0])]))
        embed = vllm_pooling.Client(Client(), vllm_pooling.VL_EMBED)
        self.assertEqual(asyncio.run(embed.infer(["猫", dict(image="QQ==")])), [[1.0], [1.0]])
        kinds = sorted(body["messages"][1]["content"][0]["type"] for body in sent)
        self.assertEqual(kinds, ["image_url", "text"])
        sent.clear()
        rerank = vllm_pooling.Client(Client(), vllm_pooling.VL_RERANK)
        self.assertEqual(asyncio.run(rerank.infer(dict(image="QQ=="), ["文字", dict(image="QQ==")])),
                         [(1, 0.9), (0, 0.1)])
        self.assertEqual(sent[0]["query"]["content"][0]["type"], "image_url")
        self.assertEqual(sent[0]["documents"][0], "文字")

    @unittest.skipUnless(VISION, "OpenCV required")
    def test_figures_and_charts_are_cut_out_of_the_page(self):
        import numpy as np
        import paddle_vl

        class Result:
            json = dict(res=dict(parsing_res_list=[dict(block_label="text", block_bbox=[0, 0, 900, 90]),
                                                   dict(block_label="chart", block_bbox=[10.5, 100, 410, 400]),
                                                   dict(block_label="image", block_bbox=[0, 0, 20, 20])]))
        boxes = paddle_vl.figure_boxes(Result())
        self.assertEqual(boxes, [[10, 100, 410, 400], [0, 0, 20, 20]])
        self.assertIsNone(paddle_vl.figure_boxes(object()))
        cut = library.crops(np.zeros((500, 900, 3), np.uint8), boxes)
        self.assertEqual([c.shape for c in cut], [(300, 400, 3)], "small decorations are dropped")

    def test_reranker_scores_follow_its_order(self):
        from services import External

        class Ranker:
            async def infer(self, query, docs):
                return [(2, 0.9), (0, 0.5), (1, 0.1)]
        api = External({"doc": {"model": "m"}, "query": {"model": "m"}}, None)
        api.native["rerank"] = Ranker()
        self.assertEqual(asyncio.run(api.scored("q", ["a", "b", "c"], 3))[0], (2, 0.9))
        self.assertEqual(asyncio.run(api.rank("q", ["a", "b", "c"])), [2, 0, 1])

    def test_busy_time_counts_overlaps_once(self):
        self.assertEqual(library.busy([(0, 2), (1, 3), (5, 6)]), 4)
        self.assertEqual(list(library.outside(0, 10, [(2, 3), (5, 7)])), [(0, 2), (3, 5), (7, 10)])

    def test_clear_keeps_sources_and_records(self):
        self.build(Api())
        self.assertEqual(library.clear(self.root/"libraries"), 1)
        self.assertEqual(library.libraries(self.root/"libraries"), [])
        self.assertEqual(len(library.runs(self.root/"runs.jsonl")), 1)
        self.assertTrue((self.data/"a"/"one.md").is_file())

    def test_every_library_ever_built_can_still_be_searched(self):
        for name in ("text", "light", "plain", "textpdf", "multimodal"):
            spec = library.ALL_PIPELINES[name]
            self.assertTrue(spec["words"])
            self.assertEqual(bool(spec["picture"]), name in ("light", "multimodal"))
        self.assertEqual(set(library.PIPELINES), {"plain", "textpdf", "multimodal"})

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "faiss required")
    def test_online_chain_can_search_a_library(self):
        from campus import load
        from types import SimpleNamespace
        api = Api()
        api.model = "e"
        self.build(api)
        session = SimpleNamespace(root=self.root/"session", indexes={"own": "kept"}, index_specs={}, index_pipelines={})
        session.root.mkdir()
        library.publish(self.root/"libraries", session)
        ident = next(i for i in session.indexes if i.startswith("lib-"))
        self.assertEqual(session.index_specs[ident], ("e", "INT8"))
        hit = load(session.root/ident, api)(vector("图书馆"))[0]
        self.assertEqual((hit["source"], bool(hit["date"])), ("datasets/a/deep/two.txt", True))
        # a multimodal library built with the Runtime models recorded BGE's name; it reads as the VL model's
        built = library.Library(self.root/"libraries", "demo").path/"manifest.json"
        built.write_text(json.dumps(dict(json.loads(built.read_text("utf-8")), pipeline="multimodal")), "utf-8")
        other = SimpleNamespace(root=self.root/"other", indexes={}, index_specs={}, index_pipelines={})
        other.root.mkdir()
        library.publish(self.root/"libraries", other)
        api.model = library.vllm_pooling.MODELS[library.VL_EMBED][0]
        self.assertTrue(load(other.root/ident, api)(vector("图书馆")))
        library.clear(self.root/"libraries")
        library.publish(self.root/"libraries", session)
        self.assertEqual(session.indexes, {"own": "kept"})
        self.assertFalse((session.root/ident).exists())

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "faiss required")
    def test_a_library_of_an_older_manifest_is_searched_and_published(self):
        from campus import load
        from types import SimpleNamespace
        api = Api()
        api.model = "e"
        _, target, _ = self.build(api)
        path = target.path/"manifest.json"
        built = json.loads(path.read_text("utf-8"))
        later = ("pipeline", "impl", "ocr_used", "pdf", "chunking", "size", "overlap")
        for old in (None, "light", "text"):
            manifest = {k: v for k, v in built.items() if k not in later}
            path.write_text(json.dumps(dict(manifest, **{"pipeline": old} if old else {})), "utf-8")
            with self.subTest(pipeline=old):
                row = library.libraries(self.root/"libraries")[0]
                self.assertEqual((row["pipeline"], row["size"]), (old or "light", library.UNNAMED_SIZE))
                chunks, matrix, _, _ = target.load()
                self.assertEqual(library.nearest(chunks, matrix, vector("图书馆"), 1)[0]["file"],
                                 "datasets/a/deep/two.txt")
                session = SimpleNamespace(root=self.root/f"old-{old}", indexes={}, index_specs={}, index_pipelines={})
                session.root.mkdir()
                library.publish(self.root/"libraries", session)
                (ident,) = session.indexes
                self.assertEqual(session.index_pipelines[ident], old or "light")
                self.assertTrue(load(session.root/ident, api)(vector("图书馆")))

    def test_bad_file_is_listed_and_cancel_keeps_progress(self):
        (self.data/"a"/"bad.txt").write_bytes(b"\xff\xfe\x00")
        status, _, progress = self.build(Api())
        self.assertEqual((status, [r["file"] for r in progress["failed"]]), ("done", ["datasets/a/bad.txt"]))

        library.delete(self.root/"libraries", "demo")
        cancel = threading.Event()

        class Stop(Api):
            async def embed(self, role, texts):
                if texts != [library.WARMUP]:
                    cancel.set()
                return await super().embed(role, texts)
        status, target, progress = self.build(Stop(), cancel=cancel)
        self.assertEqual((status, progress["published"], progress["hint"]), ("stopped", False, "已取消，未发布（可续建）"))
        self.assertIsNone(target.manifest())  # nothing is published, only a checkpoint
        self.assertEqual(library.libraries(self.root/"libraries")[0]["state"], "unpublished")
        point = library.status(target.root)[2]
        self.assertFalse(library.manifest_of(target.root, point)["complete"])
        status, _, progress = self.build(Api())
        self.assertEqual((status, progress["reused"]), ("done", len(target.manifest()["files"])-2))

    @unittest.skipUnless(VISION and POPPLER, "Poppler and OpenCV required")
    def test_sample_pdfs_split_into_text_scans_and_figures(self):
        work = self.root/"work"
        work.mkdir()
        with mock.patch("library.read_text", return_value=""):
            texts, pictures = library.extract(library.SAMPLES.resolve()/"campus-transport.pdf", work,
                                              {}, lambda: None, self.fail)
            self.assertEqual([page for page, _ in texts], [1, 2])
            self.assertEqual([(page, origin) for page, origin, _ in pictures], [(1, "figure")])
            texts, pictures = library.extract(library.SAMPLES.resolve()/"equipment-scan.pdf", work,
                                              {}, lambda: None, self.fail)
            self.assertEqual((texts, [origin for _, origin, _ in pictures]), ([], ["scan"]))


class Lamps(unittest.TestCase):
    def progress(self):
        return dict(activity={key: [0, float("-inf")] for key in library.LAMPS}, errors=[])

    def view(self, progress):
        builder = library.Builder()
        builder.state = dict(progress, status="running", started=0.0)
        return builder.view()

    def test_stage_is_lit_during_and_shortly_after_its_calls(self):
        progress, lock = self.progress(), threading.Lock()
        with mock.patch.object(library.time, "monotonic", return_value=100.0):
            with library.lamp(progress, lock, "doc"):
                self.assertEqual(self.view(progress)["active"], ["doc"])
            self.assertEqual(self.view(progress)["active"], ["doc"])
        with mock.patch.object(library.time, "monotonic", return_value=100.0+library.LAMP_HOLD+1):
            view = self.view(progress)
        self.assertEqual((view["active"], view["errors"]), ([], []))
        self.assertNotIn("activity", view)

    def test_only_a_failing_call_marks_the_stage_as_broken(self):
        progress, lock = self.progress(), threading.Lock()
        for error in (InputError("bad file"), library.Stopped()):
            with self.assertRaises(type(error)), library.lamp(progress, lock, "parse"):
                raise error
        self.assertEqual(progress["errors"], [])
        for _ in range(2):
            with self.assertRaises(RuntimeError), library.lamp(progress, lock, "image"):
                raise RuntimeError("service gone")
        self.assertEqual(progress["errors"], ["image"])
        self.assertEqual([(e["stage"], e["message"]) for e in self.view(progress)["error_log"]],
                         [("image", "service gone")]*2)


class Load(unittest.TestCase):
    def test_load_of_a_build_beside_the_idle_time_before_it(self):
        def cpu(ts, p, e):
            return json.dumps(dict(source="cpu", ts=ts, P=dict(percent=p), E=dict(percent=e), ram_gb=10))
        gpu = dict(source="GPU1", pci="0000:00:02.0", percent=80, mhz=1500, gb=5)
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp)/"host.jsonl"
            samples.write_text("\n".join([cpu(50_000, 2, 1), cpu(61_000, 99, 99), cpu(71_000, 40, 10),
                                          json.dumps(dict(gpu, ts=72_000)), cpu(73_000, 60, 30),
                                          cpu(90_000, 5, 5)])+"\n", "utf-8")
            rows = {r["name"]: r for r in metrics_export.summary(samples, 70_000, 80_000, idle_until=60_000)}
        self.assertEqual(rows["CPU P 核占用 %"], dict(name="CPU P 核占用 %", idle=2, mean=50, peak=60))
        self.assertEqual((rows["CPU E 核占用 %"]["mean"], rows["iGPU 占用 %"]["mean"]), (20, 80))
        self.assertIsNone(rows["iGPU 占用 %"]["idle"])


class PdfModes(unittest.TestCase):
    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_forced_ocr_reads_every_page_and_never_the_text_layer(self):
        import cv2
        import numpy as np
        calls = []

        def poppler(work, *cmd):
            calls.append(cmd[0])
            if cmd[0] == "pdfinfo":
                return b"Pages: 2"
            if cmd[0] == "pdftoppm":
                cv2.imwrite(str(work/"scan.png"), np.full((20, 20, 3), 255, np.uint8))
            return b"text layer" if cmd[0] == "pdftotext" else b"h\nh\n"

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(library, "poppler", poppler), \
                mock.patch.object(library, "read_text", lambda *a: "recognised words"):
            trace = library.Timed()
            texts, pictures = library.extract(Path(tmp)/"a.pdf", Path(tmp), {}, lambda: None, self.fail,
                                              trace, pdf="ocr", illustrations=False)
        self.assertEqual(texts, [(1, "recognised words"), (2, "recognised words")])
        self.assertNotIn("pdftotext", calls)
        self.assertEqual((trace.counts["pages"], trace.counts["page_ocr"], pictures), (2, 2, []))
        self.assertEqual({k: len(v) for k, v in trace.spans.items() if k not in ("det", "rec")}, {"render": 2, "ocr": 2})

    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_a_picture_index_takes_a_scanned_page_whole_and_of_other_pages_the_figures(self):
        import cv2
        import numpy as np

        def poppler(work, *cmd):
            if cmd[0] == "pdfinfo":
                return b"Pages: 2"
            if cmd[0] == "pdftoppm":
                cv2.imwrite(str(work/"scan.png"), np.full((300, 300, 3), 255, np.uint8))
            if cmd[0] == "pdftotext":
                return b"" if cmd[2] == "2" else b"text layer"
            return b"h\nh\n"

        def read_text(image, work, config, trace=None, layout=None):
            layout.append([[0, 0, 200, 150]])
            return "recognised words"

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(library, "poppler", poppler), \
                mock.patch.object(library, "read_text", read_text):
            texts, pictures = library.extract(Path(tmp)/"a.pdf", Path(tmp), {}, lambda: None, self.fail,
                                              pdf="ocr", ocr_pictures=False)
        self.assertEqual([page for page, _ in texts], [1, 2])
        self.assertEqual([(page, origin, image.shape[:2]) for page, origin, image in pictures],
                         [(1, "figure", (150, 200)), (2, "figure", (150, 200))])  # page 2 is the scan

    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_only_what_the_layout_boxed_becomes_a_picture(self):
        import cv2
        import numpy as np

        def poppler(work, *cmd):
            if cmd[0] == "pdfinfo":
                return b"Pages: 1"
            self.assertEqual(cmd[0], "pdftoppm")  # no embedded bitmaps, no look for a text layer
            cv2.imwrite(str(work/"scan.png"), np.full((300, 300, 3), 255, np.uint8))

        for boxes, warned in (([], 0), (None, 1)):
            def read_text(image, work, config, trace=None, layout=None):
                if boxes is not None:
                    layout.append(boxes)
                return "recognised words"
            warnings = []
            with self.subTest(boxes=boxes), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(library, "poppler", poppler), \
                    mock.patch.object(library, "read_text", read_text):
                _, pictures = library.extract(Path(tmp)/"a.pdf", Path(tmp), {}, lambda: None, warnings.append,
                                              pdf="ocr", ocr_pictures=False)
                self.assertEqual((pictures, len(warnings)), ([], warned))


class NoOcr(unittest.TestCase):
    """Without OCR only text files and the text layer give text; pictures serve the picture index alone."""

    def test_setup_has_nothing_to_deploy(self):
        setup = library.ocr_setup(dict(ocr=dict(impl="none", deploy="split", steps=dict(det=dict(device="CPU")))))
        self.assertEqual(setup, dict(impl="none", deploy=None, steps={}))
        self.assertEqual(library.ocr_setup(dict(impl="none")), setup)
        self.assertEqual(library.ocr_services(setup), {})

    def extract(self, name, illustrations):
        import cv2
        import numpy as np
        calls, warnings = [], []

        def poppler(work, *cmd):
            calls.append(cmd[0])
            if cmd[0] == "pdfinfo":
                return b"Pages: 2"
            if cmd[0] == "pdftoppm":
                cv2.imwrite(str(work/"scan.png"), np.full((20, 20, 3), 255, np.uint8))
            if cmd[0] == "pdftotext":
                return b"a text layer long enough to count" if cmd[2] == "1" else b""
            return b"h\nh\n"

        def read_text(*a):
            raise AssertionError("OCR was called")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(library, "poppler", poppler), \
                mock.patch.object(library, "read_text", read_text):
            source = Path(tmp)/name
            source.write_bytes(library.encode(np.full((40, 60, 3), 255, np.uint8), 64))
            trace = library.Timed()
            texts, pictures = library.extract(source, Path(tmp), None, lambda: None, warnings.append, trace,
                                              illustrations=illustrations, ocr=False)
        return texts, [(page, origin) for page, origin, _ in pictures], trace.counts, calls, warnings

    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_text_pipeline_skips_scans_and_pictures(self):
        texts, pictures, counts, calls, warnings = self.extract("a.pdf", False)
        self.assertEqual(([page for page, _ in texts], pictures), ([1], []))
        self.assertEqual((counts["no_text_pages"], "page_ocr" in counts), (1, False))
        self.assertNotIn("pdftoppm", calls)
        self.assertIn("无文字层", warnings[0])
        self.assertEqual(self.extract("a.png", False)[:2], ([], []))

    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_picture_index_takes_scans_and_pictures_unread(self):
        texts, pictures, counts, calls, _ = self.extract("a.pdf", True)
        self.assertEqual(([page for page, _ in texts], pictures), ([1], [(2, "scan")]))
        self.assertEqual((counts["scan_pages"], "page_ocr" in counts, "no_text_pages" in counts), (1, False, False))
        self.assertEqual(self.extract("a.png", True)[:2], ([], [(1, "file")]))


@unittest.skipUnless(VISION, "needs numpy and OpenCV")
class PipelineBuild(Folders):
    """What each pipeline reads of a folder with text files, a PDF and a picture."""

    def build(self, pipeline, dirs=("datasets",), name="demo", pdf=True, mode="text", words=None):
        import numpy as np
        if not (self.data/"b"/"photo.png").exists():  # rewritten files would not come from the cache
            (self.data/"b"/"photo.png").write_bytes(library.encode(np.full((40, 60, 3), 255, np.uint8), 64))
        if pdf and not (self.data/"b"/"doc.pdf").exists():
            (self.data/"b"/"doc.pdf").write_bytes(b"%PDF")
        files, skipped = library.scan(self.data, list(dirs))
        target = library.Library(self.root/"libraries", name)

        class Embed:
            async def infer(self, inputs):
                return [vector(i) if isinstance(i, str) else [0.0, 0.0, 0.0, 1.0] for i in inputs]

        def poppler(work, *cmd):
            if cmd[0] == "pdfinfo":
                return b"Pages: 1"
            if cmd[0] == "pdftoppm":
                (work/"scan.png").write_bytes(library.encode(np.full((40, 60, 3), 255, np.uint8), 64))
            return "图书馆文字层".encode() if cmd[0] == "pdftotext" else b"h\nh\n"

        self.ocr_calls = 0

        def read_text(image, work, config, trace=None, layout=None):
            self.ocr_calls += 1  # the warmup swallows what this raises
            if words is None:
                raise AssertionError("OCR was called")
            return words

        async def healthy():
            pass
        api, progress = Api(), {}
        api.config = {}  # a build that reads no page has no use for the settings of OCR
        api.native[library.VL_EMBED] = Embed()
        impl = library.PIPELINES[pipeline]["ocr"]
        with mock.patch.object(library, "poppler", poppler), mock.patch.object(library, "read_text", read_text):
            status = asyncio.run(target.build(
                files, skipped, list(dirs), dict(doc="e", image="s"), api, "siglip", progress, threading.Event(),
                healthy, True, {}, self.root/"runs.jsonl", None, None, pipeline, None, mode,
                impl=impl[0] if impl else "none", deploy="split" if impl else None))
        return status, target, progress, len(skipped)

    def reasons(self, progress, scanned):
        return sorted((row["file"].rsplit("/")[-1], row["reason"].split(" / ")[0])
                      for row in progress["skipped"][scanned:])

    def test_plain_reads_text_files_only(self):
        status, target, progress, scanned = self.build("plain")
        self.assertEqual((status, progress["done"], progress["total"], progress["failed"]), ("done", 5, 5, []))
        self.assertEqual(self.reasons(progress, scanned), [("doc.pdf", "纯文本流水线不处理 PDF"),
                                                           ("photo.png", "纯文本流水线不处理 PDF")])
        self.assertEqual((progress["chunks"], progress["images"], progress["skipped_count"]), (3, 0, scanned+2))
        record = library.runs(self.root/"runs.jsonl")[0]
        self.assertEqual((record["ocr_used"], record["skipped"]), (False, scanned+2))

    def test_text_and_pdf_leaves_pictures_and_takes_no_figures(self):
        status, target, progress, scanned = self.build("textpdf")  # the PDF has a text layer
        self.assertEqual((status, progress["failed"], progress["chunks"], progress["images"]), ("done", [], 4, 0))
        self.assertEqual(self.reasons(progress, scanned), [("photo.png", "文本 PDF 流水线不处理图片")])
        self.assertNotIn("figures", {row["key"] for row in progress["stages"]})

    def test_ocr_used_says_whether_it_was_called(self):
        status, target, progress, _ = self.build("multimodal", mode="ocr", words="recognised words")
        self.assertEqual((status, progress["ocr_used"], target.manifest()["ocr_used"]), ("done", True, True))
        # everything from the cache: nothing is called now, but what is published was read with it
        status, target, progress, _ = self.build("multimodal", mode="ocr")
        self.assertEqual((progress["reused"], progress["ocr_used"]), (progress["done"], False))
        self.assertEqual((self.ocr_calls, progress["ocr_warmed"]), (0, False))  # nothing to read: no warmup
        self.assertTrue(target.manifest()["ocr_used"])
        self.assertFalse(library.runs(self.root/"runs.jsonl")[0]["ocr_used"])

    def test_multimodal_without_a_pdf_calls_no_ocr_and_embeds_pictures_twice(self):
        status, target, progress, _ = self.build("multimodal", ["datasets/b"], pdf=False, mode="ocr")
        self.assertEqual((status, progress["failed"], progress["chunks"], progress["images"]), ("done", [], 1, 1))
        _, _, pictures, siglip = target.load()
        self.assertEqual((siglip.shape[0], target.vl_vectors().shape[0], pictures[0]["origin"]), (1, 1, "file"))
        self.assertFalse(target.manifest()["ocr_used"])
        self.assertEqual((self.ocr_calls, progress["ocr_warmed"]), (0, False))
        self.assertFalse(library.libraries(self.root/"libraries")[0]["ocr_used"])

    def test_a_text_layer_leaves_the_warmed_ocr_unused(self):
        status, target, progress, _ = self.build("textpdf", words="warmup 123")
        self.assertEqual((status, self.ocr_calls, progress["ocr_used"], progress["ocr_warmed"]), ("done", 1, False, True))
        self.assertTrue(library.runs(self.root/"runs.jsonl")[0]["ocr_warmed"])

    def test_nothing_the_pipeline_reads_publishes_nothing_and_keeps_what_was_there(self):
        only = self.data/"c"
        only.mkdir()
        (only/"doc.pdf").write_bytes(b"%PDF")
        status, target, progress, _ = self.build("plain", ["datasets/c"], name="empty")
        self.assertEqual((status, progress["done"]), ("done", 1))
        self.assertIn("0 个可索引文件", progress["note"])
        self.assertFalse(target.path.exists())
        self.assertIn("0 个可索引文件", library.runs(self.root/"runs.jsonl")[0]["note"])
        self.build("plain", ["datasets/a"])
        kept = library.Library(self.root/"libraries", "demo")
        before = (kept.path/"manifest.json").read_bytes()
        self.build("plain", ["datasets/c"])
        self.assertEqual((kept.path/"manifest.json").read_bytes(), before)

    def test_what_another_pipeline_cached_is_not_reused(self):
        self.build("plain", ["datasets/a"])
        self.assertEqual(self.build("plain", ["datasets/a"])[2]["reused"], 2)
        self.assertEqual(self.build("textpdf", ["datasets/a"])[2]["reused"], 0)


class Official(unittest.TestCase):
    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_the_picture_goes_to_the_official_pipeline_and_its_text_is_kept_whole(self):
        import numpy as np

        class Pool:
            asked = []

            def ask(self, request):
                self.asked.append(request)
                return dict(text="T\n官方结果", spent=dict(det=[1, 5.0], rec=[2, 7.0], unwarp=[1, 3.0]))

        with tempfile.TemporaryDirectory() as tmp:
            source, work = Path(tmp)/"a.png", Path(tmp)/"work"
            work.mkdir()
            source.write_bytes(library.encode(np.full((40, 60, 3), 255, np.uint8), 64))
            trace = library.Timed()
            std = dict(pool=Pool(), urls={"std_det": "http://127.0.0.1:1"})
            texts, pictures = library.extract(source, work, dict(std=std), lambda: None, self.fail, trace)
        self.assertEqual(texts, [(1, "T\n官方结果")])  # no filtering of this demo's own
        self.assertEqual((Pool.asked[0]["op"], Pool.asked[0]["urls"]), ("ocr", std["urls"]))
        self.assertEqual((trace.counts["det"], trace.counts["rec"], trace.counts["unwarp"]), (1, 2, 1))
        self.assertEqual(len(trace.spans["unwarp"]), 1)


class LongLines(unittest.TestCase):
    @unittest.skipUnless(VISION, "needs numpy and OpenCV")
    def test_wide_line_is_cut_between_characters(self):
        import numpy as np
        from ocr import pieces
        line = np.full((48, 1000, 3), 255, np.uint8)
        line[10:40, ::20] = 0
        line[:, 250:262] = line[:, 530:542] = 255  # gaps
        parts = pieces(line)
        self.assertTrue(all(p.shape[1] <= 320 for p in parts))
        self.assertEqual(sum(p.shape[1] for p in parts), 1000)
        self.assertEqual(len(pieces(line[:, :300])), 1)


class Presets(unittest.TestCase):
    def test_rename_keeps_place_and_settings(self):
        config = dict(route=dict(doc="CPU"), image="", workers=None, pipeline="textpdf", pdf="ocr")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            library.save_preset(path, "a", config)
            library.save_preset(path, "b", dict(config, pdf="text"))
            rows = library.save_preset(path, "a", None, "c")
            self.assertEqual([(r["name"], r["pdf"]) for r in rows], [("c", "ocr"), ("b", "text")])
            with self.assertRaises(InputError):
                library.save_preset(path, "c", None, "b")
            self.assertEqual([r["name"] for r in library.save_preset(path, "c", None)], ["b"])

    def test_an_old_configuration_is_not_overwritten_under_its_name(self):
        config = dict(route=dict(doc="CPU"), image="", workers=None, pipeline="textpdf")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            for old in (dict(name="old", pipeline="light", route={}), dict(name="older", route={})):
                path.write_text(json.dumps([old]), "utf-8")
                before = path.read_bytes()
                with self.assertRaises(InputError):
                    library.save_preset(path, f"  {old['name']} ", config)
                self.assertEqual(path.read_bytes(), before)

    def test_the_services_used_are_kept_with_a_configuration(self):
        config = dict(route=dict(doc="B70"), image="", workers=None, pipeline="textpdf",
                      services=[["B70/doc", "B70", 1], ["CPU/det", "CPU", None]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            self.assertEqual(library.save_preset(path, "a", config)[0]["services"], config["services"])
            for bad in ([["B70/doc", "B70"]], [["B70/doc", "B70", True]], "B70"):
                with self.assertRaises(InputError):
                    library.save_preset(path, "a", dict(config, services=bad))

    def test_each_pipeline_takes_its_own_ocr(self):
        def config(pipeline, impl):
            deploy = None if impl == "none" else "whole" if impl == "vlov" else "split"
            steps = (dict(whole=dict(device="UHD770")) if impl == "vlov" else
                     dict(layout=dict(device="CPU"), vlrec=dict(device="B70")) if impl == "vl" else {})
            impl_steps = dict(impl=impl, deploy=deploy, steps=steps)
            return dict(route=dict(doc="CPU"), image="", workers=None, pipeline=pipeline, pdf="text",
                        impl=impl, deploy=deploy, ocr=impl_steps)
        allowed = dict(plain=("none",), textpdf=("own",), multimodal=("vl", "vlov"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            for pipeline, impls in allowed.items():
                for impl in ("none", "own", "vl", "vlov"):
                    with self.subTest(pipeline=pipeline, impl=impl):
                        if impl in impls:
                            library.save_preset(path, pipeline+impl, config(pipeline, impl))
                        else:
                            with self.assertRaises(InputError):
                                library.save_preset(path, pipeline+impl, config(pipeline, impl))
            for old in ("light", "text"):
                with self.assertRaises(InputError):
                    library.save_preset(path, old, config(old, "own"))

    def test_a_configuration_of_an_old_pipeline_can_only_be_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"presets.json"
            path.write_text(json.dumps([dict(name="old", pipeline="light", route={})]), "utf-8")
            with self.assertRaises(InputError):
                library.save_preset(path, "old", None, "new")
            self.assertEqual(library.save_preset(path, "old", None), [])


class Chunking(unittest.TestCase):
    def test_neighbouring_short_paragraphs_are_joined_up_to_one_chunk(self):
        self.assertEqual(library.merge_short("36\n\n32\n\n工单总数"), "36\n32\n工单总数")
        long = "字"*390
        self.assertEqual(library.merge_short(f"标题\n\n{long}\n\n结尾很长的一段话超过剩余空间", 400),
                         f"标题\n{long}\n\n结尾很长的一段话超过剩余空间")


class Cut(unittest.TestCase):
    def test_size_and_overlap_are_chosen_within_the_model_limit(self):
        from campus import split_text
        text = "".join(chr(0x4e00+i) for i in range(250))
        parts = [row["text"] for row in split_text(text, "a", "library", "2026-01-01", 100, 20)]
        self.assertEqual([len(p) for p in parts], [100, 100, 90])
        self.assertEqual(parts[0][-20:], parts[1][:20])
        self.assertEqual([library.valid_cut(*cut) for cut in ((400, 40), (500, 0), (501, 40), (100, 51), (400, "40"))],
                         [True, True, False, False, False])


    def test_a_record_that_names_no_cut_keeps_the_one_it_was_made_with(self):
        self.assertEqual((library.CHUNK_MODE, library.CHUNK_SIZE, library.CHUNK_OVERLAP), ("merge", 450, 50))
        self.assertEqual((library.UNNAMED_SIZE, library.UNNAMED_OVERLAP), (400, 40))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"old").mkdir()
            manifest = dict(name="old", dirs=[], total=0, chunks=0, images=0, complete=True, updated=0,
                            failed=0, signature={}, files={})
            (Path(tmp)/"old"/"manifest.json").write_text(json.dumps(manifest), "utf-8")
            row = library.libraries(Path(tmp))[0]
        self.assertEqual((row["chunking"], row["size"], row["overlap"]), ("paragraph", 400, 40))


def release(base, name="demo", marker="x"):
    """One published generation, written the way a build does it."""
    root = base/name
    previous = library.status(root)[1]
    gen = library.STORE.begin(root)
    out = library.folder(root, gen)
    (out/"thumbs").mkdir()
    (out/"thumbs"/"0123456789abcdef-0.jpg").write_text(marker)
    manifest = dict(name=name, dirs=[], total=0, chunks=0, images=0, complete=True, updated=1, failed=[],
                    signature={}, files={}, previous_published_gen=previous)
    (out/"manifest.json").write_text(json.dumps(manifest), "utf-8")
    library.STORE.point(root, "CURRENT", gen)
    library.STORE.end(root)
    return gen


class Generations(unittest.TestCase):
    """Who reads what, and what may be removed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base/"demo"

    def gens(self):
        return sorted(p.name for p in (self.root/"gens").iterdir())

    def legacy(self):
        (self.root/"thumbs").mkdir(parents=True)
        (self.root/"thumbs"/"0123456789abcdef-0.jpg").write_text("legacy")
        (self.root/"manifest.json").write_text(json.dumps(dict(
            name="demo", dirs=[], total=0, chunks=0, images=0, complete=True, updated=1, failed=[],
            signature={}, files={})), "utf-8")

    def checkpoint(self, age=0):
        gen = library.STORE.begin(self.root)
        (library.folder(self.root, gen)/"manifest.json").write_bytes(
            (self.root/"manifest.json").read_bytes() if (self.root/"manifest.json").exists() else json.dumps(dict(
                name="demo", dirs=[], total=0, chunks=0, images=0, complete=False, updated=1, failed=[],
                signature={}, files={})).encode())
        library.STORE.point(self.root, "PENDING", gen)
        library.STORE.end(self.root)
        then = time.time()-age
        os.utime(self.root/"PENDING", (then, then))
        return gen

    def picture(self, gen):
        return library.thumbnail(self.base, "demo", "0123456789abcdef-0", gen)

    def test_a_slow_reader_outlives_two_publications(self):
        first = release(self.base, marker="one")
        with library.STORE.read(self.root) as held:
            second, third = release(self.base, marker="two"), release(self.base, marker="three")
            self.assertEqual((held, self.picture(first)), (first, b"one"))
            self.assertEqual(self.gens(), sorted([first, second, third]))
        self.assertEqual(self.gens(), sorted([second, third]))
        self.assertEqual(self.picture(second), b"two")
        for gone in (first, "not-a-generation"):
            with self.assertRaises(library.Gone):
                self.picture(gone)

    def test_nothing_is_deleted_while_one_library_is_read(self):
        release(self.base)
        release(self.base, "other")
        with library.STORE.read(self.root):
            with self.assertRaises(library.Conflict):
                library.delete(self.base, "demo")
            with self.assertRaises(library.Conflict):
                library.clear(self.base)
            self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["demo", "other"])
        self.assertEqual(library.clear(self.base), 2)

    def test_the_old_layout_is_served_until_its_successor_is_replaced(self):
        self.legacy()
        with library.STORE.read(self.root) as held:
            release(self.base)
            self.assertEqual((held, self.picture("legacy")), ("legacy", b"legacy"))
        self.assertTrue((self.root/"manifest.json").is_file())  # the generation before the current one
        release(self.base)
        self.assertFalse(any((self.root/part).exists() for part in ("manifest.json", "thumbs")))
        with self.assertRaises(library.Gone):
            self.picture("legacy")

    def test_a_broken_pointer_is_reported_and_never_falls_back(self):
        self.legacy()
        (self.root/"CURRENT").write_text("1700000000000-0123abcd\n")
        self.assertEqual(library.libraries(self.base)[0]["state"], "broken")
        with self.assertRaisesRegex(InputError, "损坏"), library.STORE.read(self.root):
            pass
        library.STORE.startup(self.base)
        self.assertTrue((self.root/"thumbs").is_dir())
        library.delete(self.base, "demo")
        self.assertFalse(self.root.exists())

    def test_an_old_checkpoint_expires_without_taking_the_library(self):
        week = 8*86400
        self.legacy()
        self.checkpoint(week)
        library.STORE.startup(self.base)
        self.assertEqual((library.status(self.root)[0], library.status(self.root)[2]), ("legacy", None))
        self.assertEqual(self.picture("legacy"), b"legacy")
        shutil.rmtree(self.root)
        fresh = self.checkpoint()
        library.STORE.startup(self.base)
        self.assertEqual(library.status(self.root)[2], fresh)
        self.assertEqual(library.libraries(self.base)[0]["state"], "unpublished")
        os.utime(self.root/"PENDING", (time.time()-week,)*2)
        library.STORE.startup(self.base)
        self.assertFalse(self.root.exists())

    def test_the_published_one_before_survives_a_newer_failed_one(self):
        first, second = release(self.base), release(self.base)
        (self.root/"gens"/"9999999999999-0123abcd").mkdir()  # left by a build that died
        library.STORE.startup(self.base)
        self.assertEqual(self.gens(), sorted([first, second]))

    def test_an_unsynced_directory_keeps_both_sides_of_a_pointer(self):
        for name in ("CURRENT", "PENDING"):
            with self.subTest(name=name):
                shutil.rmtree(self.root, ignore_errors=True)
                first = release(self.base)
                old = first if name == "CURRENT" else self.checkpoint()
                gen = library.STORE.begin(self.root)
                (library.folder(self.root, gen)/"manifest.json").write_bytes(
                    (library.folder(self.root, first)/"manifest.json").read_bytes())
                broken = threading.Event()
                broken.set()

                def sync(path):
                    if broken.is_set():
                        raise OSError("no")
                with mock.patch.object(library_store, "fsync_dir", sync), \
                        mock.patch.object(library_store, "SYNC_RETRY", .02):
                    self.assertFalse(library.STORE.point(self.root, name, gen))
                    library.STORE.end(self.root)
                    self.assertLessEqual({old, gen}, set(self.gens()))
                    broken.clear()
                    for _ in range(200):
                        if not library.STORE.unsynced.get(self.root):
                            break
                        time.sleep(.02)
                self.assertFalse(library.STORE.unsynced.get(self.root))
                library.STORE.startup(self.base)
                self.assertIn(gen, self.gens())

    def test_a_link_that_cannot_be_made_is_copied_and_a_broken_disk_stops(self):
        source, target = self.base/"from", self.base/"to"
        for folder in (source, target):
            folder.mkdir()
        (source/"a").write_text("a")
        (source/"b").write_text("b")

        def fail(number):
            def link(*args):
                raise OSError(number, "no")
            return link
        with mock.patch.object(os, "link", fail(errno.EXDEV)):
            self.assertTrue(library_store.adopt(source, target, ["a", "b"]))
        self.assertEqual((target/"b").read_text(), "b")
        shutil.rmtree(target)
        target.mkdir()
        with mock.patch.object(os, "link", fail(errno.EIO)):
            self.assertFalse(library_store.adopt(source, target, ["a", "b"]))
        self.assertEqual(list(target.iterdir()), [])
        with mock.patch.object(os, "link", fail(errno.ENOSPC)), self.assertRaises(library_store.Fatal):
            library_store.adopt(source, target, ["a", "b"])
        self.assertEqual(list(target.iterdir()), [])
        real = open

        def broken(failing):
            def opened(path, mode):
                if ("w" in mode) == (failing == "write") and Path(path).name.startswith("b"):
                    raise OSError(errno.EIO if failing == "read" else errno.ENOSPC, "no")
                return real(path, mode)
            return mock.patch.object(library_store, "open", opened, create=True)
        with mock.patch.object(os, "link", fail(errno.EXDEV)):
            with broken("read"):  # computed anew
                self.assertFalse(library_store.adopt(source, target, ["a", "b"]))
            self.assertEqual(list(target.iterdir()), [])
            with broken("write"), self.assertRaises(library_store.Fatal):
                library_store.adopt(source, target, ["a", "b"])
            self.assertEqual(list(target.iterdir()), [])

    def failing_sync(self):
        broken = threading.Event()
        broken.set()
        real = library_store.fsync_dir

        def sync(path):
            if broken.is_set():
                raise OSError("no")
            real(path)
        for patch in (mock.patch.object(library_store, "fsync_dir", sync),
                      mock.patch.object(library_store, "SYNC_RETRY", .02)):
            patch.start()
            self.addCleanup(patch.stop)
        return broken

    def settled(self):
        for _ in range(200):
            if self.root not in library.STORE.retrying:
                time.sleep(.1)  # the cleanup that follows
                return
            time.sleep(.02)
        self.fail("still retrying")

    def test_a_removed_checkpoint_is_kept_until_the_removal_is_durable(self):
        release(self.base)
        pending = self.checkpoint()
        broken = self.failing_sync()
        library.STORE.drop_pending(self.root)
        library.STORE.cleanup(self.root)
        self.assertIn(pending, self.gens())  # a power cut may bring PENDING back
        broken.clear()
        self.settled()
        self.assertNotIn(pending, self.gens())

    def test_a_failed_sync_at_start_stops_readers_from_reclaiming(self):
        release(self.base)
        stray = "9999999999999-0123abcd"
        (self.root/"gens"/stray).mkdir()
        broken = self.failing_sync()
        library.STORE.startup(self.base)
        with library.STORE.read(self.root):
            pass
        self.assertIn(stray, self.gens())
        broken.clear()
        self.settled()
        self.assertNotIn(stray, self.gens())

    def test_a_change_made_while_a_retry_is_succeeding_stays_protected(self):
        first = release(self.base)
        pending = self.checkpoint()
        entered, leave, calls = threading.Event(), threading.Event(), []

        def sync(path):
            calls.append(1)
            if len(calls) == 2:  # the retry: it succeeds, but only after the next change has failed
                entered.set()
                leave.wait(5)
                return
            if len(calls) < 4:
                raise OSError("no")
        with mock.patch.object(library_store, "fsync_dir", sync), \
                mock.patch.object(library_store, "SYNC_RETRY", .2):
            self.assertFalse(library.STORE.point(self.root, "CURRENT", first))
            self.assertTrue(entered.wait(5))
            library.STORE.drop_pending(self.root)
            leave.set()
            time.sleep(.05)
            library.STORE.cleanup(self.root)
            self.assertIn(pending, self.gens())
            self.settled()
        self.assertNotIn(pending, self.gens())


class Jobs(unittest.TestCase):
    """One cancel means one job, and publishing cannot be cancelled."""

    def start(self, builder, work):
        done = threading.Event()
        builder.start("demo", work, done.set)
        return done

    def test_cancel_and_commit_exclude_each_other(self):
        builder = library.Builder()
        gate, committed, leave = threading.Event(), threading.Event(), threading.Event()

        def first(progress, cancel):
            gate.wait(5)
            return "stopped" if not cancel.commit() else "done"
        done = self.start(builder, first)
        a = builder.view()
        with self.assertRaises(InputError):
            builder.cancel(None)
        builder.cancel(a["id"])
        self.assertEqual(builder.view()["status"], "cancelling")
        with self.assertRaises(library.Conflict):
            builder.cancel(a["id"])
        gate.set()
        done.wait(5)
        self.assertEqual(builder.view()["status"], "stopped")

        def second(progress, cancel):
            self.assertTrue(cancel.commit())
            committed.set()
            leave.wait(5)
            return "done"
        done = self.start(builder, second)
        committed.wait(5)
        b = builder.view()
        self.assertEqual(b["status"], "committing")
        for ident in (a["id"], b["id"]):  # the job before, and one that is publishing
            with self.assertRaises(library.Conflict):
                builder.cancel(ident)
        leave.set()
        done.wait(5)
        last = builder.view()
        with self.assertRaises(library.Conflict):
            builder.cancel(b["id"])
        self.assertEqual((last["status"], last["job_seq"], last["boot"]), ("done", 2, a["boot"]))
        self.assertLess(a["seq"], b["seq"])
        self.assertLess(b["seq"], last["seq"])

    def test_lists_are_numbered_in_the_order_they_were_collected(self):
        builder = library.Builder()
        names, got = ["demo"], []
        entered, leave = threading.Event(), threading.Event()

        def slow():
            found = list(names)
            entered.set()
            leave.wait(5)
            return dict(libraries=found)
        first = threading.Thread(target=lambda: got.append(builder.lists(slow)))
        first.start()
        entered.wait(5)
        names.clear()  # deleted while the first is still collecting, and no job ends
        second = threading.Thread(target=lambda: got.append(builder.lists(lambda: dict(libraries=list(names)))))
        second.start()
        second.join(.2)
        self.assertTrue(second.is_alive())
        leave.set()
        first.join(5)
        second.join(5)
        self.assertEqual([row["libraries"] for row in sorted(got, key=lambda row: row["list_ver"])], [["demo"], []])
        self.assertEqual(len({row["list_ver"] for row in got}), 2)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
class Publication(Folders):
    build = Build.build

    def current(self):
        root = self.root/"libraries"/"demo"
        return library.status(root)[1]

    def stopping(self):
        cancel = threading.Event()

        class Stop(Api):
            async def embed(self, role, texts):
                if texts != [library.WARMUP]:
                    cancel.set()
                return await super().embed(role, texts)
        return self.build(Stop(), cancel=cancel)

    def change(self):
        for path in [self.data/"a"/"one.md", self.data/"a"/"deep"/"two.txt", self.data/"b"/"three.md"]:
            path.write_text(path.read_text("utf-8")+" 更新", "utf-8")

    def test_a_cancelled_rebuild_leaves_the_library_and_is_resumed(self):
        self.build(Api())
        first = self.current()
        self.change()
        status, target, progress = self.stopping()
        self.assertEqual((status, self.current()), ("stopped", first))
        self.assertIn("旧版仍可检索", progress["hint"])
        self.assertEqual(len(library.Library(target.base, "demo", first).load()[0]), 3)
        self.assertEqual(library.libraries(target.base)[0]["state"], "pending")
        api = Api()
        status, _, progress = self.build(api)
        self.assertEqual((status, progress["published"], progress["reused"], api.embedded), ("done", True, 1, 2))
        self.assertNotEqual(self.current(), first)
        self.assertIsNone(library.status(target.root)[2])
        self.assertEqual(len(target.load()[0]), 3)

    def test_the_old_layout_is_reused_on_its_first_migration(self):
        _, target, _ = self.build(Api())
        old = target.path
        for part in ("manifest.json", "cache", "thumbs"):
            (old/part).rename(target.root/part)
        shutil.rmtree(target.root/"gens")
        (target.root/"CURRENT").unlink()
        self.assertEqual(library.status(target.root)[0], "legacy")
        api = Api()
        status, _, progress = self.build(api)
        self.assertEqual((status, progress["reused"], api.embedded), ("done", 3, 0))
        self.assertEqual(library.status(target.root)[0], "current")
        self.assertEqual(len(library.Library(target.base, "demo", "legacy").load()[0]), 3)

    def test_a_file_that_cannot_be_made_durable_is_computed_again(self):
        self.build(Api())
        first = self.current()
        bad = sorted((library.Library(self.root/"libraries", "demo").path/"cache").glob("*.npz"))[0].name
        real = library_store.fsync_file

        def sync(path):
            if path.name == bad:
                raise OSError(errno.EIO, "no")
            real(path)
        with mock.patch.object(library_store, "fsync_file", sync), self.assertRaises(OSError):
            self.build(Api())
        self.assertEqual(self.current(), first)
        self.assertEqual(len(library.Library(self.root/"libraries", "demo").load()[0]), 3)
        library.STORE.suspect.clear()  # a restart: only what is on disk is still known
        api = Api()
        status, target, progress = self.build(api)
        self.assertEqual((status, progress["reused"], api.embedded), ("done", 2, 1))
        self.assertNotEqual(self.current(), first)
        self.assertFalse((target.root/"RECOMPUTE").exists())

    def test_failed_load_figures_do_not_turn_a_published_build_into_a_failed_one(self):
        self.build(Api())
        first = self.current()
        status, target, progress = self.build(Api(), measure=mock.Mock(side_effect=TypeError("bad sample")))
        self.assertEqual((status, progress["published"]), ("done", True))
        self.assertNotEqual(self.current(), first)
        self.assertIn("负载统计失败", str(progress["warnings"]))

    def test_cancel_while_indexing_and_failures_around_the_commit(self):
        self.build(Api())
        first = self.current()
        cancel = threading.Event()
        with mock.patch.object(library.Library, "index", lambda *a: cancel.set()):
            status, _, progress = self.build(Api(), cancel=cancel)
        self.assertEqual((status, progress["published"], self.current()), ("stopped", False, first))
        with mock.patch.object(library.Library, "index", side_effect=OSError("full")), self.assertRaises(OSError):
            self.build(Api())
        self.assertEqual(self.current(), first)
        self.assertIsNotNone(library.status(self.root/"libraries"/"demo")[2])
        with mock.patch.object(library.STORE, "drop_pending", side_effect=OSError("late")):
            status, _, progress = self.build(Api())
        self.assertEqual((status, progress["published"]), ("done", True))
        self.assertNotEqual(self.current(), first)
        self.assertIn("late", [row["reason"] for row in progress["warnings"]])

    def test_a_full_disk_publishes_nothing(self):
        self.build(Api())
        first = self.current()
        self.change()
        with mock.patch.object(Path, "write_bytes", side_effect=OSError(errno.ENOSPC, "full")), \
                self.assertRaises(library_store.Fatal):
            self.build(Api())
        self.assertEqual(self.current(), first)

    def test_when_every_file_fails_nothing_is_published(self):
        self.build(Api())
        first = self.current()
        self.change()

        class Broken(Api):
            async def embed(self, role, texts):
                if texts != [library.WARMUP]:
                    raise RuntimeError("bad")
                return await super().embed(role, texts)
        status, _, progress = self.build(Broken())
        self.assertEqual((status, progress["published"], self.current()), ("failed", False, first))


class Searching(unittest.TestCase):
    def test_a_replaced_service_has_its_answer_dropped(self):
        import web
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            gen = release(base)
            found = []

            class Services:
                last_use = {}

                def __init__(self, seen):
                    self.seen = seen

                async def observe(self, ids):
                    return {ident: ("online", self.seen) for ident in ids}

            async def office(*args):
                return dict(text=[], images=[]), {}
            handler = web.Handler.__new__(web.Handler)
            handler.server = mock.Mock(libraries=base, mode="demo")
            handler.server.catalog.native = set()
            handler.respond = lambda status, **body: found.append((status, body))
            manifest = dict(signature={}, pipeline="plain")
            with mock.patch.object(web, "office", office), \
                    mock.patch.object(library.Library, "load", lambda self: ([], None, [], None)), \
                    mock.patch.object(library.Library, "manifest", lambda self: manifest):
                for seen in ("same", "other"):
                    handler.library_services = lambda data, keys, seen=seen: (
                        Services(seen), {}, dict(query_embedding=("m", "i")), dict(query_embedding="X/doc"),
                        {"X/doc": "same"}, None, None, None)
                    ask = lambda: handler.library_search(dict(name="demo", query="q"))
                    if seen == "same":
                        ask()
                    else:
                        with self.assertRaisesRegex(InputError, "服务已更换"):
                            ask()
            self.assertEqual((found[0][0], found[0][1]["gen"], len(found)), (200, gen, 1))


class RerankAlwaysRuns(unittest.TestCase):
    """A query picture is reranked whatever serves the reranker, B70 vLLM or OpenVINO Runtime."""

    def test_picture_and_word_queries_keep_the_reranker(self):
        import web
        used = []

        async def search(api, target, query, picture, kind, usable):
            used.append((picture is not None, usable.get(library.VL_RERANK)))
            return [], {}

        async def office(*args):
            return await next(a for a in args if getattr(a, '__name__', '') == "operation")(mock.Mock())
        ids = dict(vllm_vl_embedding="vl_embedding:CPU", vllm_vl_rerank="vl_rerank:CPU", image="siglip:CPU")

        class Services:
            last_use, bind = {}, staticmethod(lambda *a: None)

            async def observe(self, wanted):
                return {ident: ("online", 1) for ident in wanted}
        with tempfile.TemporaryDirectory() as tmp:
            handler = web.Handler.__new__(web.Handler)
            handler.server = mock.Mock()
            handler.server.catalog.native = set()
            handler.respond = lambda status, **body: None
            handler.library_services = lambda data, keys: (
                Services(), {}, {k: ("m", "INT8") for k in keys}, {k: ids[k] for k in keys},
                {ids[k]: 1 for k in keys}, {}, "siglip", None)
            target = library.Library(Path(tmp).resolve(), "demo")
            manifest = dict(signature={}, pipeline="multimodal")
            with mock.patch.object(web, "office", office), \
                    mock.patch.object(library, "multimodal_search", search), \
                    mock.patch.object(library, "query_picture", lambda data: "aGk="), \
                    mock.patch.object(target, "load", lambda: ([], None, [], None)), \
                    mock.patch.object(target, "manifest", lambda: manifest):
                vl = {k: ids[k] for k in ("vllm_vl_embedding", "vllm_vl_rerank")}
                for data in (dict(picture="aGk=", vl=vl), dict(query="q", vl=vl)):
                    handler.search_generation(target, data)
        self.assertEqual(used, [(True, "vl_rerank:CPU"), (False, "vl_rerank:CPU")])


class MultimodalSearchIsWhole(unittest.TestCase):
    """A multimodal search wants every service of its chain; it does not answer with a part of it."""

    def test_a_missing_service_refuses_the_search(self):
        import web
        keys = dict(vllm_vl_embedding="vl", image="siglip", vllm_vl_rerank="rank")
        built = dict(vllm_vl_embedding="m · INT8", image="m · INT8")

        class Services:
            last_use, bind = {}, staticmethod(lambda *a: None)
        with tempfile.TemporaryDirectory() as tmp:
            handler = web.Handler.__new__(web.Handler)
            handler.server = mock.Mock()
            target = library.Library(Path(tmp).resolve(), "demo")

            def refused(data, ids, online, signature, said):
                handler.library_services = lambda data, wanted: (
                    Services(), {}, {k: ("m", "INT8") for k in ids}, ids,
                    {i: 1 for i in online}, {}, "siglip", None)
                manifest = dict(signature=signature, pipeline="multimodal")
                with mock.patch.object(web, "office") as office, \
                        mock.patch.object(library, "query_picture", lambda data: "aGk="), \
                        mock.patch.object(target, "load", lambda: ([], None, [], None)), \
                        mock.patch.object(target, "manifest", lambda: manifest):
                    with self.assertRaisesRegex(InputError, said):
                        handler.search_generation(target, dict(data, vl=dict(
                            vllm_vl_embedding="vl", vllm_vl_rerank="rank")))
                    office.assert_not_called()
            words, picture, everyone = dict(query="q"), dict(picture="aGk="), set(keys.values())
            for data in (words, picture):
                refused(data, keys, everyone-{"rank"}, built, "多模态重排未执行，服务未启动")
                refused(data, {k: v for k, v in keys.items() if k != "vllm_vl_rerank"}, everyone, built,
                        "多模态重排未执行，未选模型")
                refused(data, keys, everyone-{"vl"}, built, "多模态检索未执行")
                refused(data, keys, everyone, dict(built, vllm_vl_embedding="other"), "Model differs")
            refused(picture, keys, everyone-{"siglip"}, built, "图像检索未执行")
            refused(picture, keys, everyone, dict(built, image="other"), "Model differs")


    def test_a_request_that_names_no_model_gets_no_default(self):
        """Through the real library_services, which would fill in the B70's services."""
        import types
        import web
        vl = dict(vllm_vl_embedding="B70/vLLM/vl_embedding", vllm_vl_rerank="B70/vLLM/vl_rerank")
        catalog = types.SimpleNamespace(native={}, select=lambda route, more: ({}, {}), extra={
            **{ident: dict(key=key, profile=["m", "INT8"]) for key, ident in vl.items()},
            "siglip:CPU": dict(key="siglip", profile=["m", "INT8"])})

        class Services:
            items, last_use = dict.fromkeys(catalog.extra), {}
            public = staticmethod(lambda ident, state: dict(device="B70"))

            async def observe(self, wanted):
                return {ident: ("online", 1) for ident in wanted}
        with tempfile.TemporaryDirectory() as tmp:
            handler = web.Handler.__new__(web.Handler)
            handler.server = types.SimpleNamespace(mode="external", catalog=catalog, services=Services())
            target = library.Library(Path(tmp).resolve(), "demo")
            manifest = dict(signature={}, pipeline="multimodal")
            with mock.patch.object(web, "office", side_effect=InputError("reached inference")) as office, \
                    mock.patch.object(library, "query_picture", lambda data: "aGk="), \
                    mock.patch.object(target, "load", lambda: ([], None, [], None)), \
                    mock.patch.object(target, "manifest", lambda: manifest):
                for query in (dict(query="q"), dict(picture="aGk=")):
                    asked = dict(query, route={}, image="siglip:CPU")
                    for data in (asked, dict(asked, vl=None), dict(asked, vl={}),
                                 dict(asked, vl=dict(vllm_vl_embedding=vl["vllm_vl_embedding"]))):
                        with self.subTest(data=data), self.assertRaisesRegex(InputError, "请在 02 选择"):
                            handler.search_generation(target, data)
                office.assert_not_called()
                with self.assertRaisesRegex(InputError, "reached inference"):
                    handler.search_generation(target, dict(query="q", route={}, image="siglip:CPU", vl=vl))


class OcrRequired(unittest.TestCase):
    """Text + PDF and multimodal builds want their OCR online whatever the folder holds."""

    def test_a_stopped_ocr_refuses_the_build(self):
        import types
        import web
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for folder, name in (("texts", "a.md"), ("pictures", "a.png"), ("pdfs", "a.pdf")):
                (root/"datasets"/folder).mkdir(parents=True)
                (root/"datasets"/folder/name).write_bytes(b"x")
            handler = web.Handler.__new__(web.Handler)
            handler.server = types.SimpleNamespace(
                libraries=root/"libraries", datasets=root/"datasets",
                desk=types.SimpleNamespace(slot=threading.Lock()),
                catalog=types.SimpleNamespace(args=types.SimpleNamespace(weights=None)))

            def services(data, keys, swap):
                ids = {key: key for key in keys if not swap or key not in ("det", "rec")}
                ids.update(swap)
                online = {ident: 1 for ident in ids.values() if ident not in ("det", "rec", *swap.values())}
                return None, {}, {key: ("m", "INT8", "x") for key in ids}, ids, online, {}, None, []
            handler.library_services = services
            for pipeline, impl, std in (("textpdf", "own", "CPU"), ("multimodal", "vl", "UHD770")):
                for folder in ("texts", "pictures", "pdfs"):
                    if pipeline == "textpdf" and folder == "pictures":
                        continue  # nothing that pipeline reads
                    with self.subTest(pipeline=pipeline, folder=folder), \
                            self.assertRaisesRegex(InputError, "OCR 未启动"):
                        handler.library_build(dict(name="demo", pipeline=pipeline, impl=impl, std=std,
                                                   deploy="split", dirs=["datasets/"+folder], route={}, image=""))
            self.assertFalse(handler.server.desk.slot.locked())


class BuildTakesWhatItIsAsked(unittest.TestCase):
    """Through the real library_services: no default model and no silently changed PDF reading."""

    def test_models_and_pdf_mode(self):
        import types
        import web
        embed = "B70/vLLM/vl_embedding"
        extra = {ident: dict(key=key, profile=["m", "INT8"]) for ident, key in (
            (embed, "vllm_vl_embedding"), ("siglip:CPU", "siglip"), ("ocr_vl:CPU", "ocr_vl"),
            ("ocr_vl:UHD770", "ocr_vl"), ("ocr_own:CPU", "ocr_own"), ("ocr_std:CPU", "ocr_std"))}
        catalog = types.SimpleNamespace(native={}, extra=extra, args=types.SimpleNamespace(weights=None),
                                        select=lambda route, more: ({}, {"doc": ["m", "INT8"]}))

        class Services:
            items, last_use = dict.fromkeys([*extra, "CPU/doc"]), {}
            public = staticmethod(lambda ident, state: dict(device="CPU"))
            resolve = staticmethod(lambda key, choice: "CPU/doc")

            async def observe(self, wanted):
                return {ident: ("stopped", None) for ident in wanted}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/"datasets"/"texts").mkdir(parents=True)
            (root/"datasets"/"texts"/"a.md").write_bytes(b"x")
            handler = web.Handler.__new__(web.Handler)
            handler.server = types.SimpleNamespace(
                mode="external", catalog=catalog, services=Services(), libraries=root/"libraries",
                datasets=root/"datasets", desk=types.SimpleNamespace(slot=threading.Lock()))

            def build(said, **asked):
                data = dict(dict(name="demo", deploy="whole", dirs=["datasets/texts"], route=dict.fromkeys(("doc", "det", "rec"), "d"),
                            image="siglip:CPU"), **asked)
                with self.subTest(asked=asked), self.assertRaisesRegex(InputError, said):
                    handler.library_build(data)
            mm = dict(pipeline="multimodal", impl="vl", std="UHD770", deploy="split")
            for missing in ({}, dict(vl=None), dict(vl={}), dict(vl=dict(vllm_vl_rerank="x"))):
                build("请在 02 选择", **mm, **missing)
            # complete: on to the next check, the services that are not running
            build("OCR 未启动", **mm, vl=dict(vllm_vl_embedding=embed))
            textpdf = lambda impl, std="CPU": dict(pipeline="textpdf", impl=impl, std=std)
            build("读 PDF 文字层", **textpdf("official"), pdf="text")
            build("读 PDF 文字层", **mm, vl=dict(vllm_vl_embedding=embed), pdf="text")
            for bad in ("x", None):
                build("无效 PDF 处理方式", **textpdf("official"), pdf=bad)
            for mode in ({}, dict(pdf="ocr")):
                build("OCR 未启动", **textpdf("official"), **mode)
            for mode in ({}, dict(pdf="text"), dict(pdf="ocr")):
                build("OCR 未启动", **textpdf("own"), **mode)
            self.assertFalse(handler.server.desk.slot.locked())


class Routes(unittest.TestCase):
    def test_get_and_post(self):
        import web
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with ThreadingHTTPServer(("127.0.0.1", 0), web.Handler) as server:
                from workbench import Workbench
                server.desk = Workbench(root/"private"/"workspaces", 1)
                server.libraries, server.datasets = root/"private"/"libraries", root/"datasets"
                server.builder, server.library_js, server.mode = library.Builder(), b"//", "demo"
                threading.Thread(target=server.serve_forever, daemon=True).start()
                base = f"http://127.0.0.1:{server.server_address[1]}"
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                token, _ = server.desk.session(None, True)

                def call(path, data=None, page=True):
                    headers = {"Content-Type": "application/json", "X-Workspace": token}
                    if page:
                        headers["X-Campus-UI"] = "1"
                    body = None if data is None else json.dumps(data).encode()
                    try:
                        with opener.open(urllib.request.Request(base+path, body, headers), timeout=5) as r:
                            return r.status, r.read()
                    except urllib.error.HTTPError as exc:
                        return exc.code, exc.read()
                try:
                    status, body = call("/library")
                    self.assertEqual((status, json.loads(body)["job"]["status"]), (200, "idle"))
                    self.assertEqual(call("/library.js")[0], 200)
                    self.assertEqual(call("/library/job")[0], 200)
                    thumb = "/library/thumb?name=demo&id=0123456789abcdef-0"
                    self.assertEqual(call(thumb)[0], 404)
                    self.assertEqual(call(thumb+"&gen=1700000000000-0123abcd")[0], 410)
                    self.assertEqual(call("/library", {"action": "cancel"}, page=False)[0], 403)
                    self.assertEqual(call("/library", {"action": "cancel"})[0], 400)
                    self.assertEqual(call("/library", {"action": "cancel", "job_id": "gone"})[0], 409)
                    self.assertEqual(json.loads(call("/library", {"action": "clear"})[1]), {"removed": 0})
                    config = dict(route=dict(det="CPU"), image="siglip:CPU", workers=None, pipeline="textpdf")
                    save = lambda **kw: call("/library", dict(action="preset", **kw))
                    self.assertEqual(save(name="a", config=config)[0], 200)
                    self.assertEqual(save(name="a", config=dict(config, image="siglip:B70"))[0], 200)
                    self.assertEqual(save(name="b", config=dict(config, workers=dict(ocr=3)))[0], 400)
                    listed = json.loads(call("/library")[1])
                    self.assertGreater(listed["list_ver"], json.loads(body)["list_ver"])
                    saved = listed["presets"]
                    self.assertEqual([(r["name"], r["image"]) for r in saved], [("a", "siglip:B70")])
                    self.assertEqual(json.loads(save(name="a", config=None)[1]), {"presets": []})
                    self.assertEqual(call("/library", {"action": "delete", "name": "nothing"})[0], 400)
                    history = root/"private"/"library-runs.jsonl"
                    history.parent.mkdir(exist_ok=True)
                    history.write_text('{"ts": 1, "name": "old"}\nbroken\n{"ts": 2, "name": "other"}\n', "utf-8")
                    rename = lambda ts, name: call("/library", dict(action="rename_run", ts=ts, name=name))
                    status, body = rename(1, " 新名称 ")
                    self.assertEqual((status, [r["name"] for r in json.loads(body)["runs"]]), (200, ["other", "新名称"]))
                    self.assertIn("broken", history.read_text("utf-8"))
                    self.assertEqual((rename(3, "x")[0], rename(1, " ")[0]), (400, 400))
                    drop = lambda ts: call("/library", dict(action="delete_run", ts=ts))
                    status, body = drop(2)
                    self.assertEqual((status, [r["name"] for r in json.loads(body)["runs"]]), (200, ["新名称"]))
                    self.assertIn("broken", history.read_text("utf-8"))
                    self.assertEqual(drop(2)[0], 400)
                    pin = lambda on: json.loads(call("/library", dict(action="pin_run", ts=1, pinned=on))[1])["runs"]
                    self.assertTrue(pin(True)[0]["pinned"])
                    with history.open("a", encoding="utf-8") as more:
                        more.write("".join(f'{{"ts": {n}, "name": "later"}}\n' for n in range(10, 70)))
                    self.assertEqual([r["ts"] for r in library.runs(history)][-2:], [20, 1], "the pinned one stays")
                    pin(False)
                    self.assertNotIn(1, [r["ts"] for r in library.runs(history)])
                    self.assertEqual(call("/library", {"action": "build", "name": "../x"})[0], 400)
                    self.assertTrue(server.desk.slot.acquire(blocking=False), "slot released after an error")
                finally:
                    server.shutdown()


if __name__ == "__main__":
    unittest.main()
