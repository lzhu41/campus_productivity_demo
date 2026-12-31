"""Dataset libraries built from folders on the test machine.

Three pipelines, by what they read:

  plain       text files only; no OCR.
  textpdf     text files and the words of PDFs; scanned pages go through OCR (PP-OCRv5).
  multimodal  everything. PaddleOCR-VL reads PDF pages. Text and pictures (files, scanned
              pages, figures) are embedded with one model (Qwen3-VL-Embedding), so that words
              find pictures too; the pictures also get SigLIP2 vectors as a second way to find
              a picture by a picture, and Qwen3-VL-Reranker orders what was found.

Every file is cached on its own, so a cancelled or repeated build redoes only what is
new or changed.
"""
import asyncio
import base64
import errno
import functools
import hashlib
import importlib.util
import io
import itertools
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager, nullcontext
from datetime import date
from pathlib import Path

import std_ocr
import vllm_pooling
from campus import Trace, matrix, split_text
from ingest import InputError, poppler
from library_store import (LEGACY, STORE, Conflict, Fatal, Gone, adopt, folder, manifest_of, status,
                           sync_generation)

RUNS_LOCK = threading.Lock()  # a build finishing and a rename write the same file
log = logging.getLogger("library")

TYPES = {".txt": "text", ".md": "text", ".pdf": "pdf", ".png": "image", ".jpg": "image", ".jpeg": "image"}
SAMPLES = Path("samples/library")
NAME = re.compile(r"[\w-][\w .-]{0,39}")
MAX_FILES, MAX_BYTES, MAX_PAGES, MAX_CHUNKS = 5000, 50*1024**2, 500, 4000
MIN_FIGURE, MAX_FIGURES = 100, 20  # pixels, per page; smaller pictures are logos and rules
TOP_TEXT, TOP_IMAGES = 8, 12
IMAGE_KINDS = ("siglip", "siglip_int8")
WARMUP = "预热 warmup"
RERANK_CANDIDATES = 10
# What each pipeline loads to build, which branches a file goes through, and how it is searched;
# the file types it reads, the OCR implementations it may use (none: no OCR), whether pictures are
# read by OCR, and what it says about a file it does not read.
PIPELINES = {
    "plain": dict(build=("doc",), branches=("doc",), words=("query_embedding", "rerank"), picture=(),
                  types=("text",), ocr=(), ocr_pictures=False,
                  refused="纯文本流水线不处理 PDF / 图片 / Text files only"),
    "textpdf": dict(build=("det", "rec", "doc"), branches=("doc",), words=("query_embedding", "rerank"), picture=(),
                    types=("text", "pdf"), ocr=("official", "own"), ocr_pictures=False,
                    refused="文本 PDF 流水线不处理图片 / No pictures in this pipeline"),
    "multimodal": dict(build=("det", "rec", "vllm_vl_embedding", "image"), branches=("vl", "image"),
                       words=("vllm_vl_embedding", "vllm_vl_rerank"),
                       picture=("vllm_vl_embedding", "image", "vllm_vl_rerank"),
                       types=("text", "pdf", "image"), ocr=("vl", "vlov"), ocr_pictures=False, refused=""),
}
# Libraries built before still search the way they were built; no new one is built like this.
ALL_PIPELINES = {
    "text": dict(words=("query_embedding", "rerank"), picture=()),
    "light": dict(words=("query_embedding", "image"), picture=("image",)),
    **PIPELINES,
}
VL_EMBED, VL_RERANK = "vllm_vl_embedding", "vllm_vl_rerank"
VL_SIDE = 768  # pixels of the copy of a picture that the multimodal models are given
# stage and the unit its count is in; ocr contains det and rec
PDF_MODES = ("text", "ocr")
# "official" is PaddleOCR's own pipeline (std_ocr.py); "own" is this demo's OCR with its PDF handling
# "vl" and "vlov" are PaddleOCR-VL (paddle_vl.py), the official and zhaohb's pipeline; both are one service
# "none" is for a pipeline without OCR; it has no deployment and no steps
IMPLS = ("official", "own", "vl", "vlov", "none")
# the service that is a whole pipeline of each
WHOLE = dict(official="ocr_std", own="ocr_own", vl="ocr_vl", vlov="ocr_vlov")
DEPLOYS = ("whole", "split")  # the OCR pipeline as one service, or each model as its own
OCR_DEVICES = ("CPU", "UHD770", "B70", "NPU")
# the steps of an OCR deployment and what a message calls them
STEP_NAMES = dict(whole="整条 OCR", std_doc_ori="文档方向分类", std_unwarp="扭曲矫正", std_det="文字检测",
                  std_line_ori="行方向分类", std_rec="文字识别", layout="版面分析", vlrec="识别模型",
                  det="检测", rec="识别")
CHUNK_MODES = ("paragraph", "merge")
CHUNK_MODE, CHUNK_SIZE, CHUNK_OVERLAP = "merge", 450, 50  # of a new build; sizes in characters
# What a record, a preset or a cache key that names no size was made with. It does not follow the defaults.
UNNAMED_SIZE, UNNAMED_OVERLAP = 400, 40
# bge-large-zh takes 512 tokens and a Chinese character is about one
SIZES = range(100, 501)


def ocr_steps(impl, deploy):
    """The services of a deployment. This demo's own split has none of its own: the route names
    its detector and recogniser."""
    if deploy == "whole":
        return ("whole",)
    if impl == "vlov":
        raise InputError("该实现只有整条部署 / This implementation is deployed whole only")
    return dict(official=tuple(std_ocr.MODELS), own=(), vl=("layout", "vlrec"))[impl]


def ocr_setup(config):
    """The OCR deployment of a build or a saved configuration: dict(impl, deploy, steps), steps
    mapping each step to dict(device[, card]). Configurations from before the steps had their own
    devices name one, std, for all of them."""
    ocr = config.get("ocr")
    if ocr is None:
        impl, deploy, std = config.get("impl", "official"), config.get("deploy", "split"), config.get("std", "CPU")
    elif isinstance(ocr, dict) and set(ocr) == {"impl", "deploy", "steps"}:
        impl, deploy, steps = ocr["impl"], ocr["deploy"], ocr["steps"]
    else:
        raise InputError("无效 OCR 配置 / Invalid OCR setup")
    if impl not in IMPLS:
        raise InputError("无效 OCR 实现 / Unknown OCR implementation")
    if impl == "none":
        return dict(impl="none", deploy=None, steps={})
    if deploy not in DEPLOYS:
        raise InputError("无效 OCR 部署方式 / Unknown OCR deployment")
    if ocr is None:
        # the official VL pipeline was called whole even where its recogniser was a service of its own
        if impl == "vl":
            deploy = "whole" if std == "UHD770" else "split"
        elif impl == "vlov":
            deploy = "whole"
        steps = {step: dict(device="CPU" if step == "layout" else std) for step in ocr_steps(impl, deploy)}
    if not (isinstance(steps, dict) and set(steps) == set(ocr_steps(impl, deploy))
            and all(isinstance(row, dict) and {"device"} <= set(row) <= {"device", "card"}
                    and row["device"] in OCR_DEVICES
                    and (type(row.get("card", 0)) is int and 0 <= row.get("card", 0) < 16)
                    for row in steps.values())):
        raise InputError("无效 OCR 步骤设置 / Invalid OCR steps")
    if impl == "vl":
        if deploy == "whole" and steps["whole"]["device"] != "UHD770":
            raise InputError("PaddleOCR-VL 官方流程只有核显支持整条部署 / Whole only on the integrated GPU")
        if deploy == "split" and (steps["layout"]["device"] != "CPU" or steps["vlrec"]["device"] not in ("B70", "UHD770")):
            raise InputError("版面分析固定在 CPU，识别模型用 B70 或核显 / Layout on CPU, recogniser on a GPU")
    return dict(impl=impl, deploy=deploy, steps=steps)


def check_ocr(pipeline, impl):
    allowed = PIPELINES[pipeline]["ocr"]
    if impl not in (allowed or ("none",)):
        names = dict(plain="纯文本流水线不使用 OCR", textpdf="文本 PDF 流水线用 PP-OCRv5",
                     multimodal="多模态流水线用 PaddleOCR-VL")
        raise InputError(names[pipeline]+" / This pipeline does not take that OCR")


def ocr_services(setup):
    """{step: (role, service id)} of a setup."""
    found = {}
    for step, row in setup["steps"].items():
        device = row["device"]
        if step == "vlrec" and device == "B70":
            found[step] = ("vllm_ocrvl", "B70/vLLM/ocrvl")
            continue
        role = dict(whole=WHOLE[setup["impl"]], layout="ocr_vl", vlrec="ocrvl_ov").get(step, step)
        found[step] = (role, f"{role}:{device}")
    return found


def valid_cut(size, overlap):
    return type(size) is int and type(overlap) is int and size in SIZES and 0 <= overlap <= size//2
STAGES = (("warmup", "次"), ("parse", "文件"), ("pdftext", "页"), ("render", "页"), ("figures", "页"), ("ocr", "张图"), ("doc_ori", "次"), ("unwarp", "次"), ("det", "次"),
          ("line_ori", "次"), ("rec", "次"),
          ("chunk", "块"), ("doc", "块"), ("vlimage", "张"), ("image", "张"), ("save", "文件"))


# What a page can light up while a build runs; a stage stays lit this long after its last call,
# so that calls shorter than the page's polling interval are still seen.
LAMPS = ("parse", "pdftext", "render", "figures", "ocr", "chunk", "doc", "image", "index", "save")
LAMP_HOLD = 1.5
FILE_KINDS = ("text", "pdf", "image")  # each has a branch of its own in the diagram: "pdf/chunk"


@contextmanager
def lamp(progress, lock, key, branch=None):
    """Mark a stage as at work; a failing service or model call marks it as broken."""
    keys = [key, *([f"{branch}/{key}"] if branch else [])]
    entries = [progress["activity"][k] for k in keys]
    with lock:
        for entry in entries:
            entry[0] += 1
    try:
        yield
    except (Stopped, InputError):  # a cancel or a bad input file is not the stage's fault
        raise
    except Exception as exc:
        with lock:
            progress["errors"].extend(k for k in keys if k not in progress["errors"])
            log = progress.setdefault("error_log", [])
            if len(log) < 20:  # the page shows what went wrong, also after the file went through
                log.append(dict(stage=key, ts=int(time.time()*1000), message=(str(exc) or type(exc).__name__)[:300]))
        raise
    finally:
        with lock:
            for entry in entries:
                entry[0] -= 1
                entry[1] = time.monotonic()


def merge_short(text, size=CHUNK_SIZE):
    """Join neighbouring paragraphs while they fit one chunk: page layouts put a blank line
    between table cells and labels, which would otherwise each become a chunk of its own."""
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        if blocks and len(blocks[-1])+1+len(paragraph) <= size:
            blocks[-1] += "\n"+paragraph
        else:
            blocks.append(paragraph)
    return "\n\n".join(blocks)


def walk(folder):
    """Every plain file below a folder; hidden entries and links are not followed."""
    for current, folders, files in os.walk(folder):
        folders[:] = sorted(f for f in folders if not f.startswith(".") and not Path(current, f).is_symlink())
        for name in sorted(files):
            path = Path(current, name)
            if not name.startswith(".") and not path.is_symlink() and path.is_file():
                yield path


def resolve(datasets, choice):
    """A folder the page may name: the shipped sample set or one under datasets/."""
    if choice == "sample":
        return SAMPLES.resolve()
    parts = choice.split("/") if isinstance(choice, str) else [""]
    if parts[0] != "datasets" or any(p in ("", ".", "..") or "\\" in p or p.startswith(".") for p in parts):
        raise InputError("无效目录 / Invalid folder")
    root = datasets.resolve()
    folder = root.joinpath(*parts[1:])
    if not folder.is_dir() or folder.resolve() != folder:
        raise InputError("目录不存在 / Folder not found: "+choice)
    return folder


def readable(path):
    """Whether a file of a supported type has a size a build takes."""
    return 0 < path.stat().st_size <= MAX_BYTES


def folders(datasets):
    """What can be picked, with the number of files of each type below it."""
    found = [("sample", SAMPLES)] if SAMPLES.is_dir() else []
    if datasets.is_dir():
        found.append(("datasets", datasets))
        for current, names, _ in os.walk(datasets):
            names[:] = sorted(n for n in names if not n.startswith(".") and not Path(current, n).is_symlink())
            depth = len(Path(current).relative_to(datasets).parts)
            found += [("datasets/"+Path(current, n).relative_to(datasets).as_posix(), Path(current, n)) for n in names]
            if depth >= 2 or len(found) > 200:
                names[:] = []
    rows = []
    for ident, folder in found[:200]:
        counts = dict(text=0, pdf=0, image=0, other=0, unusable=0)
        for path in walk(folder):
            kind = TYPES.get(path.suffix.lower(), "other")
            counts[kind if kind == "other" or readable(path) else "unusable"] += 1
        rows.append(dict(id=ident, **counts))
    return rows


def scan(datasets, choices):
    """(files, skipped): files maps a shown name to a path; overlapping picks count once."""
    if not isinstance(choices, list) or not 1 <= len(choices) <= 32:
        raise InputError("请选择目录 / Pick at least one folder")
    files, skipped, seen = {}, [], set()
    for choice in choices:
        root = resolve(datasets, choice)
        for path in walk(root):
            if path in seen:
                continue
            seen.add(path)
            shown = f"{choice}/{path.relative_to(root).as_posix()}"
            if path.suffix.lower() not in TYPES:
                skipped.append(dict(file=shown, reason="不支持的格式 / Unsupported type"))
            elif not readable(path):
                skipped.append(dict(file=shown, reason="空文件或超过 50 MB / Empty or over 50 MB"))
            else:
                files[shown] = path
            if len(files) > MAX_FILES:
                raise InputError(f"超过 {MAX_FILES:,} 个文件 / Too many files")
    if not files:
        raise InputError("目录中没有可处理的文件 / Nothing to process")
    return files, skipped


def encode(image, side, quality=90):
    import cv2
    scale = side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def decode(path):
    import cv2
    import numpy as np
    try:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise InputError("图像无法解码 / Unreadable image")
    return image


def query_picture(body):
    """A picture sent as a query, reduced to what the image model is given."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
    if image is None:
        raise ValueError("Unreadable image")
    return base64.b64encode(encode(image, 448, 95)).decode()


def read_text(image, work, config, trace=None, layout=None):
    """OCR of one picture or page. The official pipeline gets the picture as it is; this demo's own
    OCR reduces very large ones first, to bound the file. A service that analyses the layout
    adds to layout the boxes of the pictures and charts it found on the page."""
    import cv2
    if config.get("std"):
        path = work / "ocr.png"
        cv2.imwrite(str(path), image)
        return official(config["std"], trace, op="ocr", image=str(path))["text"]
    from ocr import recognize
    scale = 2200 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    path = work / "ocr.png"
    cv2.imwrite(str(path), image)
    if config.get("service"):  # this demo's OCR or PaddleOCR-VL as one service
        answer = official(config["service"], trace, op="ocr", image=str(path))
        if layout is not None and answer.get("figures") is not None and scale >= 1:
            layout.append(answer["figures"])
        return answer["text"]
    return recognize(path, config, trace, full=True)


def official(std, trace, **request):
    """One request to the official pipeline; its model calls are added to the trace."""
    answer = std["pool"].ask(dict(request, urls=std["urls"]))
    if trace is not None:
        for stage, (calls, ms) in answer["spent"].items():
            trace.counts[stage] = trace.counts.get(stage, 0)+calls
            trace[stage] = trace.get(stage, 0)+ms
    return answer


def figures(path, page, work):
    """Pictures embedded in a text page, without masks and small decorations."""
    bounds = ["-f", str(page), "-l", str(page)]
    listing = poppler(work, "pdfimages", *bounds, "-list", str(path)).decode("utf-8", "replace")
    wanted = []
    for line in listing.splitlines()[2:]:
        cells = line.split()
        if len(cells) > 4 and cells[2] == "image" and min(int(cells[3]), int(cells[4])) >= MIN_FIGURE:
            wanted.append(int(cells[1]))
    if not wanted:
        return []
    for old in work.glob("figure-*"):
        old.unlink()
    poppler(work, "pdfimages", *bounds, "-png", str(path), "figure")
    found = {int(p.stem.rpartition("-")[2]): p for p in work.glob("figure-*.png")}
    return [found[n] for n in wanted[:MAX_FIGURES] if n in found]


def crops(image, boxes):
    """The parts of a rendered page inside the boxes, without small decorations."""
    found = []
    for left, top, right, bottom in boxes:
        part = image[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)]
        if min(part.shape[:2]) >= MIN_FIGURE:
            found.append(part)
    return found[:MAX_FIGURES]


def extract(path, work, ocr_config, check, warn, trace=None, lit=lambda key: nullcontext(), pdf="text",
            illustrations=True, ocr=True, types=("text", "pdf", "image"), ocr_pictures=True, refused=""):
    """One file -> ([(page, text)], [(page, origin, picture as BGR array)]).

    pdf="text" reads a page's text layer and runs OCR only on scanned pages and pictures;
    pdf="ocr" takes all words from OCR: every page is rendered and recognised. lit(stage) marks a
    stage at work. A file that is not of one of the types raises Skipped(refused).

    illustrations says that there is a picture index: it takes picture files and the figures of
    pages. With pdf="ocr" those are only the regions the layout analysis boxed. ocr_pictures says
    whether picture files and figures are read by OCR too. Without ocr nothing is recognised.
    """
    texts, pictures = [], []
    trace = Trace() if trace is None else trace
    std = (ocr_config or {}).get("std")
    if std:  # the official pipeline reads rendered pages only and takes no pictures out of them
        pdf, illustrations = "ocr", False
    if not ocr:
        pdf = "text"

    kind = TYPES[path.suffix.lower()]
    if kind not in types:
        raise Skipped(refused)

    def recognise(page, image, layout=None):
        start = time.perf_counter()
        trace.counts["ocr_called"] = 1
        try:
            with lit("ocr"):
                text = read_text(image, work, ocr_config, trace, *([] if layout is None else [layout])).strip()
        except (ValueError, RuntimeError, OSError) as exc:
            warn(f"第 {page} 页 OCR 失败 / OCR failed: {exc}")
            return
        finally:
            trace["ocr"] = trace.get("ocr", 0)+(time.perf_counter()-start)*1000
        trace.counts["ocr"] = trace.counts.get("ocr", 0)+1
        if not std:  # a photo without writing still yields stray marks such as "T" or "-"
            text = "\n".join(line for line in text.splitlines() if sum(c.isalnum() for c in line) >= 2)
        if text:
            texts.append((page, text))
        return True

    @contextmanager
    def step(key):
        """One external PDF tool, timed per page as a stage of its own."""
        start = time.perf_counter()
        try:
            with lit(key):
                yield
        finally:
            if isinstance(trace, Timed):
                trace.spans.setdefault(key, []).append((start, time.perf_counter()))
            trace.counts[key] = trace.counts.get(key, 0)+1

    if kind == "text":
        try:
            text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").strip()
        except UnicodeError:
            raise InputError("不是 UTF-8 文本 / Not UTF-8") from None
        if not text or "\x00" in text:
            raise InputError("空白或非文本 / No readable text")
        texts.append((1, text))
    elif kind == "image":
        if illustrations or ocr and ocr_pictures:
            image = decode(path)
            pictures.append((1, "file", image))
            if ocr and ocr_pictures:
                recognise(1, image)
    else:
        info = poppler(work, "pdfinfo", str(path))
        match = re.search(rb"(?m)^Pages:\s+(\d+)", info)
        if not match:
            raise InputError("无法读取 PDF 页数 / Unreadable PDF")
        if int(match[1]) > MAX_PAGES:
            warn(f"仅处理前 {MAX_PAGES} 页 / Only the first {MAX_PAGES} pages")
        for page in range(1, min(int(match[1]), MAX_PAGES)+1):
            check()
            trace.counts["pages"] = trace.counts.get("pages", 0)+1
            bounds = ["-f", str(page), "-l", str(page)]
            def render(count="page_ocr"):
                trace.counts[count] = trace.counts.get(count, 0)+1
                with step("render"):
                    if std:
                        official(std, None, op="render", pdf=str(path), page=page, out=str(work / "scan.png"))
                        return decode(work / "scan.png")
                    poppler(work, "pdftoppm", *bounds, "-scale-to", "2000", "-singlefile", "-png", str(path), "scan")
                    return decode(work / "scan.png")

            def embedded():
                with step("figures"):
                    return [decode(figure) for figure in figures(path, page, work)]

            def words():
                with step("pdftext"):
                    out = poppler(work, "pdftotext", *bounds, "-enc", "UTF-8", str(path), "-")
                return out.decode("utf-8", "replace").strip()

            if pdf == "ocr":
                image = render()
                layout = []
                read = recognise(page, image, layout)  # its figures are part of the page that was just read
                # a picture index takes what the layout model boxed, drawn charts included, and nothing else
                if illustrations and layout and layout[0] is not None:
                    with step("figures"):
                        pictures += [(page, "figure", crop) for crop in crops(image, layout[0])]
                elif illustrations and read:
                    warn(f"第 {page} 页没有版面信息，未取图片和图表 / No layout, figures skipped")
                continue
            text = words()
            if text:
                texts.append((page, text))
                if illustrations:
                    try:
                        for image in embedded():
                            pictures.append((page, "figure", image))
                            if ocr and ocr_pictures:
                                recognise(page, image)
                    except InputError as exc:
                        warn(f"第 {page} 页插图未提取 / Figures skipped: {exc}")
            elif ocr or illustrations:
                image = render("page_ocr" if ocr else "scan_pages")
                pictures.append((page, "scan", image))
                if ocr:
                    recognise(page, image)
            else:
                trace.counts["no_text_pages"] = trace.counts.get("no_text_pages", 0)+1
                warn(f"第 {page} 页无文字层，未使用 OCR，已跳过 / No text layer")
    return texts, pictures


class Timed(Trace):
    """Trace that also remembers when each piece of OCR time was spent."""

    def __init__(self):
        self.spans = {}
        super().__init__()

    def __setitem__(self, key, value):
        if key in ("ocr", "doc_ori", "unwarp", "det", "line_ori", "rec"):
            end = time.perf_counter()
            self.spans.setdefault(key, []).append((end-(value-self.get(key, 0))/1000, end))
        super().__setitem__(key, value)


def timeline(spans, started):
    """When each stage was at work, in ms after the build began; gaps under 0.2 s are closed."""
    found = {}
    for key, pieces in spans.items():
        merged = []
        for a, b in sorted(pieces):
            if b <= started or b <= a:
                continue
            a = max(a, started)
            if merged and a-merged[-1][1] < .2:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if merged:
            found[key] = [[round((a-started)*1000), round((b-started)*1000)] for a, b in merged[:400]]
    return found


def busy(spans):
    """Seconds during which at least one of the intervals was running."""
    total, until = 0.0, float("-inf")
    for start, end in sorted(spans):
        total += max(0.0, end-max(start, until))
        until = max(until, end)
    return total


def outside(start, end, holes):
    """The parts of start..end that no hole covers."""
    for low, high in sorted(holes):
        if low > start:
            yield start, min(low, end)
        start = max(start, high)
    if start < end:
        yield start, end


class Stopped(Exception):
    pass


class Skipped(InputError):
    """A file that the pipeline does not read."""


PAGE_STATS = ("no_text_pages", "scan_pages")  # counted for files taken from the cache too


class Library:
    """One directory under private/libraries/: manifest, per-file cache and thumbnails.

    Its content is in generations (library_store): gen names one, without it the published one."""

    def __init__(self, base, name, gen=None):
        if not isinstance(name, str) or not NAME.fullmatch(name) or name.endswith((".", " ")):
            raise InputError("名称限 40 字内的文字、数字、空格、-、_、. / Invalid name")
        self.name, self.base, self.root, self.gen = name, base, base/name, gen

    @property
    def path(self):
        gen = self.gen or status(self.root)[1]
        return folder(self.root, gen) if gen else self.root

    def manifest(self):
        gen = self.gen or status(self.root)[1]
        return manifest_of(self.root, gen) if gen else None

    def write(self, path, data):
        """Always a new file: the old one may be shared with another generation."""
        tmp = path.with_name(path.name+".tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            if exc.errno in (errno.ENOSPC, errno.EIO):
                raise Fatal("写入失败 / Write failed: "+str(exc)[:200]) from exc
            raise

    def cached(self, ident, key, signature):
        try:
            entry = json.loads((self.path/"cache"/f"{ident}.json").read_text("utf-8"))
        except (OSError, ValueError):
            return None
        complete = (self.path/"cache"/f"{ident}.npz").is_file()
        return entry if complete and entry["key"] == key and entry["signature"] == signature else None

    def take(self, ident, key, signature, full, target):
        """The cache entry of one file, carried into the target; None if it is not all there."""
        import numpy as np
        entry = self.cached(ident, key, signature)
        if not entry:
            return None
        try:
            with np.load(self.path/"cache"/f"{ident}.npz") as vectors:
                for kind in ("text", "image", "vlimage"):
                    vectors[kind]
            names = [f"cache/{ident}.npz"]
            for image in entry["images"]:
                names.append(f"thumbs/{image['thumb']}.jpg")
                if full:
                    names.append(f"thumbs/{image['thumb']}.full.jpg")
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            return None
        names.append(f"cache/{ident}.json")
        if not all((self.path/name).is_file() for name in names):
            return None
        return entry if adopt(self.path, target.path, names) else None

    async def build(self, files, skipped, dirs, signature, api, image_kind, progress, cancel, healthy,
                    reuse=False, models=None, runs=None, workers=None, config=None, pipeline="textpdf",
                    measure=None, pdf="text", chunking=CHUNK_MODE,
                    size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, impl="own", deploy="split"):
        """signature names the models; a change redoes every file. progress is a shared dict.

        Without workers the files go through the chain one at a time. With workers =
        dict(ocr=, doc=, image=) several files are in flight, each stage takes at most that
        many calls, and a file's text and pictures are embedded side by side.
        Without reuse every file runs through the whole chain, which is what a performance
        measurement wants. The stage times of a build are kept in the runs file.
        """
        import numpy as np
        spec = PIPELINES[pipeline]
        branches = spec["branches"]
        root = self.root
        published, previous, pending = status(root)
        if published == "broken":
            raise InputError("资料库损坏，请删除后重建 / Library broken, delete it first")
        prior = published != "never"
        sources = [Library(self.base, self.name, gen) for gen in (previous, pending) if gen] if reuse else []
        out, published = None, False
        ocr = impl != "none"
        called, read = [], []  # OCR was called by this build; files that were read with OCR
        warmed = []  # it was warmed up, which by itself reads no file
        ocr_config = api.config.get("ocr", {}) if ocr else None
        done, failed, today, broken = {}, [], date.today().isoformat(), []
        progress.update(total=len(files), done=0, reused=0, chunks=0, images=0, failed=failed,
                        skipped=skipped[:200], skipped_count=len(skipped), warnings=[], stages=[], kinds={},
                        **dict.fromkeys(PAGE_STATS, 0))
        counts, spans = {}, {}
        lock = threading.Lock()
        progress.update(errors=[], activity={key: [0, float("-inf")] for key in
                                             (*LAMPS, *(f"{b}/{k}" for b in FILE_KINDS for k in LAMPS))})
        lit = functools.partial(lamp, progress, lock)
        limits = {key: asyncio.Semaphore((workers or {}).get(key, 1)) for key in ("ocr", "doc", "image")}
        inflight = workers["ocr"]+max(workers["doc"], workers["image"]) if workers else 1

        def add(key, start, count, pieces=None):
            counts[key] = counts.get(key, 0)+count
            spans.setdefault(key, []).extend([(start, time.perf_counter())] if pieces is None else pieces)

        def table():
            rows = []
            for key, unit in STAGES:
                if counts.get(key):
                    pieces = spans.get(key, [])
                    rows.append(dict(key=key, unit=unit, count=counts[key],
                                     ms=round(sum(max(0, b-a) for a, b in pieces)*1000, 1),
                                     busy_ms=round(busy(pieces)*1000, 1)))
            return rows

        def check():
            if cancel.is_set() or broken:
                raise Stopped

        def identify(shown):
            return hashlib.sha1(shown.encode()).hexdigest()[:16]

        def cache_key(path):
            info = path.stat()
            # the way PDFs were read is part of what a cached file is
            return [info.st_size, info.st_mtime_ns, pipeline,
                    *([] if spec["ocr_pictures"] else ["no-pic-ocr"]),
                    *(["ocr"] if pdf == "ocr" else []),
                    *(["layout-figures"] if "image" in branches else []),
                    *([impl] if impl != "own" else []),
                    *(["whole"] if deploy == "whole" else []),
                    *(["merge"] if chunking == "merge" else []),
                    *([size, overlap] if (size, overlap) != (UNNAMED_SIZE, UNNAMED_OVERLAP) else [])]

        def unread(shown, path):
            """A file OCR is for that no earlier generation can give."""
            kind = TYPES[path.suffix.lower()]
            if kind not in spec["types"] or not (kind == "pdf" or kind == "image" and spec["ocr_pictures"]):
                return False
            ident = identify(shown)
            if ident in STORE.distrusted(root):
                return True
            try:
                key = cache_key(path)
            except OSError:
                return False
            return not any(source.cached(ident, key, signature) for source in sources)

        async def warm(work):
            """First calls are slower; keep them out of the stage times."""
            start = time.perf_counter()
            # OCR is warmed only for a file that will be read, not for a folder without PDFs or all cached
            reads = ocr and any(unread(shown, path) for shown, path in files.items())
            try:
                with lit("doc"):
                    if "vl" in branches:
                        await api.native[VL_EMBED].infer([WARMUP])
                    else:
                        await api.embed("doc", [WARMUP])
                import cv2
                import numpy as np
                image = np.full((96, 320, 3), 255, np.uint8)
                cv2.putText(image, "warmup 123", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 2)
                if reads:
                    warmed.append(True)
                    with lit("ocr"):
                        # every official pipeline process loads now, not during the first files
                        count = (workers or {}).get("ocr", 1) if impl == "official" else 1
                        homes = [work/str(n) for n in range(count)]
                        for home in homes:
                            home.mkdir(exist_ok=True)
                        await asyncio.gather(*(asyncio.to_thread(read_text, image, home, ocr_config) for home in homes))
                if "image" in branches:
                    with lit("image"):
                        await api.native[image_kind].infer([], [base64.b64encode(encode(image, 224)).decode()])
                if "vl" in branches:
                    with lit("doc"):
                        await api.native[VL_EMBED].infer([dict(image=base64.b64encode(encode(image, 224)).decode())])
            except Exception:
                pass  # a broken service shows up, with its message, on the first file
            add("warmup", start, 1)

        async def one(shown, path, ident, key, work):
            warnings, trace = [], Timed()
            here = functools.partial(lit, branch=TYPES[path.suffix.lower()])
            spent = dict(parse_ms=0.0, pdftext_ms=0.0, render_ms=0.0, figures_ms=0.0, ocr_ms=0.0, doc_ms=0.0,
                         image_ms=0.0)
            begun = time.perf_counter()
            async with limits["ocr"]:
                check()
                start = time.perf_counter()
                try:
                    with here("parse"):
                        texts, pictures = await asyncio.to_thread(extract, path, work, ocr_config, check,
                                                                  warnings.append, trace,
                                                                  here, pdf, "image" in branches, ocr,
                                                                  spec["types"], spec["ocr_pictures"],
                                                                  spec["refused"])
                finally:
                    if trace.counts.get("ocr_called"):
                        called.append(True)
                    end = time.perf_counter()
                    tools = ("pdftext", "render", "figures", "ocr")
                    holes = [span for tool in tools for span in trace.spans.get(tool, [])]
                    add("parse", start, 1, outside(start, end, holes))
                    for tool in tools:  # not "key": that names this file's cache entry
                        spent[f"{tool}_ms"] = sum(b-a for a, b in trace.spans.get(tool, []))*1000
                    spent["parse_ms"] = max(0.0, (end-start)*1000-sum(b-a for a, b in holes)*1000)
                    for stage in (*tools, "doc_ori", "unwarp", "det", "line_ori", "rec"):
                        add(stage, start, trace.counts.get(stage, 0), trace.spans.get(stage, []))
            start = time.perf_counter()
            chunks = []
            with here("chunk"):
                if chunking == "merge":  # per page, so that a chunk still names its page
                    pages = {}
                    for page, text in texts:
                        pages.setdefault(page, []).append(text)
                    texts = [(page, merge_short("\n\n".join(parts), size)) for page, parts in pages.items()]
                for page, text in texts:
                    for row in split_text(text, shown, "library", today, size, overlap):
                        chunks.append(dict(page=page, chunk=len(chunks)+1, text=row["text"]))
            if len(chunks) > MAX_CHUNKS:
                warnings.append(f"仅保留前 {MAX_CHUNKS:,} 块 / Chunk limit")
                del chunks[MAX_CHUNKS:]
            add("chunk", start, len(chunks))
            if "image" not in branches and pictures:
                pictures = []
                if not chunks:  # a picture without writing has nothing for a text index
                    warnings.append("图片中没有文字，本流水线不索引 / No text in the picture")
            elif not chunks and not pictures:
                raise InputError("没有可索引的内容 / Nothing to index")
            text_rows, image_rows, vl_rows, images = [], [], [], []

            async def embed_text():
                for first in range(0, len(chunks), 8):
                    batch = [c["text"] for c in chunks[first:first+8]]
                    async with limits["doc"]:
                        check()
                        start = time.perf_counter()
                        with here("doc"):
                            text_rows.extend(await (api.native[VL_EMBED].infer(batch) if "vl" in branches
                                                    else api.embed("doc", batch)))
                        add("doc", start, len(batch))
                        spent["doc_ms"] += (time.perf_counter()-start)*1000

            async def embed_pictures():
                for first in range(0, len(pictures), 8):
                    batch = pictures[first:first+8]
                    data = [base64.b64encode(encode(image, 448, 95)).decode() for _, _, image in batch]
                    async with limits["image"]:
                        check()
                        start = time.perf_counter()
                        with here("image"):
                            image_rows.extend((await api.native[image_kind].infer([], data))["image"])
                        add("image", start, len(batch))
                        spent["image_ms"] += (time.perf_counter()-start)*1000
                    for offset, (page, origin, image) in enumerate(batch, first):
                        thumb = f"{ident}-{offset}"
                        out.write(out.path/"thumbs"/f"{thumb}.jpg", encode(image, 240, 80))
                        if "vl" in branches:  # the reranker looks at the picture again when searching
                            out.write(out.path/"thumbs"/f"{thumb}.full.jpg", encode(image, VL_SIDE))
                        images.append(dict(page=page, origin=origin, thumb=thumb))

            async def embed_both():
                await embed_text()
                for first in range(0, len(pictures), 8):
                    batch = [dict(image=base64.b64encode(encode(image, VL_SIDE)).decode())
                             for _, _, image in pictures[first:first+8]]
                    async with limits["doc"]:  # the same service as the text
                        check()
                        start = time.perf_counter()
                        with here("doc"):
                            vl_rows.extend(await api.native[VL_EMBED].infer(batch))
                        add("vlimage", start, len(batch))
                        spent["image_ms"] += (time.perf_counter()-start)*1000

            steps = dict(doc=embed_text, image=embed_pictures, vl=embed_both)
            if workers:
                outcomes = await asyncio.gather(*(steps[b]() for b in branches), return_exceptions=True)
                for outcome in outcomes:
                    if isinstance(outcome, BaseException):
                        raise outcome
            else:
                for branch in branches:
                    await steps[branch]()
            entry = dict(file=shown, key=key, signature=signature, chunks=chunks, images=images, warnings=warnings,
                         ocr_used="ocr_called" in trace.counts,
                         **{name: trace.counts.get(name, 0) for name in PAGE_STATS})
            with lit("save"):
                packed = io.BytesIO()
                np.savez(packed, text=np.asarray(text_rows, dtype="float32"),
                         image=np.asarray(image_rows, dtype="float32"), vlimage=np.asarray(vl_rows, dtype="float32"))
                out.write(out.path/"cache"/f"{ident}.npz", packed.getvalue())
                out.write(out.path/"cache"/f"{ident}.json", json.dumps(entry, ensure_ascii=False).encode())
            account(TYPES[path.suffix.lower()], files=1, pages=trace.counts.get("pages", 0),
                    page_ocr=trace.counts.get("page_ocr", 0), ocr_images=trace.counts.get("ocr", 0),
                    chunks=len(chunks), chars=sum(len(c["text"]) for c in chunks), images=len(images),
                    total_ms=(time.perf_counter()-begun)*1000, **spent)
            return entry

        def account(kind, **values):
            """Totals per kind of source file; files taken from the cache are not in them."""
            row = progress["kinds"].get(kind, {})
            row = {key: round(row.get(key, 0)+value, 1) for key, value in values.items()}
            progress["kinds"] = dict(progress["kinds"], **{kind: row})  # replaced, never changed in place

        async def worker(queue, tmp):
            for shown, path in queue:
                if cancel.is_set() or broken:
                    return
                progress["current"] = shown
                ident = identify(shown)
                try:
                    key = cache_key(path)
                    entry = None
                    if ident not in STORE.distrusted(root):
                        for source in sources:  # one entry comes from one generation
                            entry = source.take(ident, key, signature, "vl" in branches, out)
                            if entry:
                                break
                    if entry:
                        progress["reused"] += 1
                    else:
                        work = Path(tmp)/ident  # files in flight must not share scratch names
                        work.mkdir()
                        try:
                            entry = await one(shown, path, ident, key, work)
                        finally:
                            shutil.rmtree(work, ignore_errors=True)
                except Stopped:
                    return
                except Fatal as exc:
                    broken.append(exc)
                    return
                except Skipped as exc:
                    progress["skipped_count"] += 1
                    progress["skipped"] = [*progress["skipped"], dict(file=shown, reason=str(exc))][:200]
                except Exception as exc:  # one bad file must not end the batch
                    if cancel.is_set():
                        return  # what a cancelled request ends with says nothing about the file
                    try:
                        await healthy()  # but a service that went away must
                    except Exception as gone:
                        broken.append(gone)
                        return
                    failed.append(dict(file=shown, reason=str(exc)[:200] or type(exc).__name__))
                else:
                    done[ident] = shown
                    # an entry cached before it said so: a PDF was read with OCR if there was one
                    if entry.get("ocr_used", ocr and TYPES[path.suffix.lower()] == "pdf"):
                        read.append(ident)
                    for name in PAGE_STATS:
                        progress[name] += entry.get(name, 0)
                    progress["chunks"] += len(entry["chunks"])
                    progress["images"] += len(entry["images"])
                    progress["warnings"] += [dict(file=shown, reason=w) for w in entry["warnings"]][:20]
                    del progress["warnings"][200:]
                progress["done"] += 1
                progress["stages"] = table()

        def checkpoint():
            """Keep what this unpublished build finished, for the next one to reuse."""
            shutil.rmtree(out.path/"index", ignore_errors=True)
            for attempt in range(2):
                if not done:
                    return
                out.prune(done)
                out.write(out.path/"manifest.json", json.dumps(manifest(False), ensure_ascii=False).encode())
                bad = sync_generation(self.base, root, out.gen)
                if not bad:
                    STORE.point(root, "PENDING", out.gen)
                    return
                discard(bad)

        def discard(bad):
            """Files that could not be made durable: their entries are computed again next time,
            and never taken from another generation that shares them."""
            idents = {path.name[:16] for path in bad if path.parent.name in ("cache", "thumbs")}
            STORE.distrust(root, idents)
            for ident in idents:
                done.pop(ident, None)
            out.prune(done)

        def manifest(complete):
            return dict(name=self.name, pipeline=pipeline, impl=impl, deploy=deploy, pdf=pdf, chunking=chunking,
                        size=size, overlap=overlap, ocr_used=bool(set(read) & set(done)),
                        dirs=dirs, signature=signature,
                        files=dict(sorted(done.items(), key=lambda item: item[1])), total=len(files),
                        chunks=progress["chunks"], images=progress["images"], failed=failed[:200],
                        skipped_count=progress["skipped_count"], complete=complete,
                        updated=int(time.time()*1000), doc_model=list((models or {}).get("doc_model", [])),
                        previous_published_gen=previous)

        state, started = "failed", time.monotonic()
        idle_until = since = int(time.time()*1000)
        zero = time.perf_counter()
        out = Library(self.base, self.name, STORE.begin(root))
        try:
            for sub in ("cache", "thumbs"):
                (out.path/sub).mkdir()
            with tempfile.TemporaryDirectory() as tmp:
                await warm(Path(tmp))
                started, since = time.monotonic(), int(time.time()*1000)
                zero = time.perf_counter()
                queue = iter(files.items())  # shared: each worker takes the next file
                await asyncio.gather(*(worker(queue, tmp) for _ in range(inflight)))
            done = dict(sorted(done.items(), key=lambda item: item[1]))
            start = time.perf_counter()
            # cancelled, then a service lost, then nothing but failures, then nothing to read
            if cancel.is_set():
                state = "stopped"
            elif broken:
                raise broken[0]
            elif not done and failed:
                progress["note"] = "没有文件建库成功 / Every file failed"
            elif not done:  # nothing this pipeline reads: nothing changes
                state = "done"
                progress["note"] = "0 个可索引文件：所选目录没有本流水线能处理的文件 / Nothing this pipeline reads"
            else:
                with lit("index"):
                    out.index(done, api.model if hasattr(api, "model") else "", today)
                with lit("save"):
                    out.write(out.path/"manifest.json", json.dumps(manifest(True), ensure_ascii=False).encode())
                    out.prune(done)
                    bad = sync_generation(self.base, root, out.gen)
                    if bad:
                        discard(bad)
                        raise OSError(f"{len(bad)} 个文件写盘失败，未发布 / Files not durable, not published")
                    if getattr(cancel, "commit", lambda: not cancel.is_set())():
                        durable = STORE.point(root, "CURRENT", out.gen)
                        published, state = True, "done"
                        if not durable:
                            progress["warnings"].append(dict(file="", reason="发布可能未持久化 / May not be durable"))
                        STORE.drop_pending(root)
                        STORE.trust(root)
                    else:
                        state = "stopped"
                add("save", start, len(done))
            progress["stages"] = table()
            return state
        except Exception as exc:
            if published:  # it is out; what failed afterwards does not take that back
                log.warning("after publishing %s: %s", self.name, exc)
                progress["warnings"].append(dict(file="", reason=str(exc)[:200]))
                return state
            if cancel.is_set():
                state = "stopped"
                return state
            raise
        finally:
            if not published:
                try:
                    checkpoint()
                except (OSError, Fatal) as exc:
                    log.warning("checkpoint of %s: %s", self.name, exc)
                    progress["warnings"].append(dict(file="", reason="新的断点未保存 / Checkpoint not saved"))
            STORE.end(root)
            progress["published"] = published
            progress["ocr_used"], progress["ocr_warmed"] = bool(called), bool(warmed)
            if not published and state != "done":
                resumable = status(root)[2]
                said = ["已取消"] if state == "stopped" else []
                if prior:
                    said += ["旧版仍可检索", *(["勾选“复用”可从断点续建"] if resumable else [])]
                else:
                    said += ["未发布（可续建）" if resumable else "未发布，无断点"]
                progress["hint"] = "，".join(said)
            if runs:
                record = dict(ts=int(time.time()*1000), name=self.name, dirs=dirs, status=state, published=published,
                              files=progress["done"], total=len(files), failed=len(failed),
                              skipped=progress["skipped_count"], reused=progress["reused"], chunks=progress["chunks"],
                              **{name: progress[name] for name in PAGE_STATS},
                              images=progress["images"], seconds=round(time.monotonic()-started, 3),
                              errors=list(progress.get("error_log", [])), kinds=progress["kinds"],
                              pipeline=pipeline, impl=impl, deploy=deploy, pdf=pdf, chunking=chunking, size=size, overlap=overlap, mode="parallel" if workers else "serial",
                              ocr_used=bool(called), ocr_warmed=bool(warmed), note=progress.get("note", ""),
                              workers=workers, config=config,
                              models={k: v for k, v in (models or {}).items() if k != "doc_model"},
                              stages=table(), timeline=timeline(spans, zero))
                if measure:
                    try:
                        record["resources"] = await asyncio.to_thread(measure, since, record["ts"], idle_until)
                    except OSError:
                        pass  # no sample file: the record simply has no load figures
                    except Exception as exc:  # statistics never decide how a build ended
                        log.warning("load figures of %s: %s", self.name, exc)
                        progress["warnings"].append(dict(file="", reason="负载统计失败 / Load figures failed"))
                    progress["resources"] = record.get("resources", [])
                try:
                    with RUNS_LOCK, runs.open("a", encoding="utf-8") as record_file:
                        record_file.write(json.dumps(record, ensure_ascii=False)+"\n")
                except Exception as exc:
                    log.warning("run record of %s: %s", self.name, exc)
                    progress["warnings"].append(dict(file="", reason="运行记录未保存 / Run record not saved"))

    def index(self, done, model, today):
        """The text index in the form the online chain reads (campus.load)."""
        import numpy as np
        docs, matrices = [], []
        for ident, shown in done.items():
            entry = json.loads((self.path/"cache"/f"{ident}.json").read_text("utf-8"))
            if entry["chunks"]:
                docs += [dict(row, source=shown, category="library", date=today) for row in entry["chunks"]]
                with np.load(self.path/"cache"/f"{ident}.npz") as vectors:
                    matrices.append(vectors["text"])
        target = self.path/"index"
        shutil.rmtree(target, ignore_errors=True)
        if not docs or not importlib.util.find_spec("faiss"):
            return
        import faiss
        data = matrix(np.concatenate(matrices))
        flat = faiss.IndexFlatIP(data.shape[1])
        flat.add(data)
        target.mkdir()
        faiss.write_index(flat, str(target/"text.faiss"))
        state = dict(model=model, docs=docs, index="text.faiss")
        self.write(target/"manifest.json", json.dumps(state, ensure_ascii=False).encode())

    def prune(self, keep):
        """Drop what belongs to files that left the folders."""
        for path in [*(self.path/"cache").iterdir(), *(self.path/"thumbs").iterdir()]:
            if path.name[:16] not in keep:
                path.unlink(missing_ok=True)

    def vl_vectors(self):
        """The multimodal vectors of the pictures, in the order load() returns their rows."""
        import numpy as np
        matrices = []
        for ident in self.manifest()["files"]:
            entry = json.loads((self.path/"cache"/f"{ident}.json").read_text("utf-8"))
            if entry["images"]:
                with np.load(self.path/"cache"/f"{ident}.npz") as vectors:
                    matrices.append(vectors["vlimage"])
        return np.concatenate(matrices) if matrices else None

    def load(self):
        """(chunk rows, chunk matrix, picture rows, picture matrix) of the current manifest."""
        import numpy as np
        manifest = self.manifest()
        if not manifest:
            raise InputError("资料库不存在 / Library not found")
        rows, matrices = dict(text=[], image=[]), dict(text=[], image=[])
        for ident, shown in manifest["files"].items():
            entry = json.loads((self.path/"cache"/f"{ident}.json").read_text("utf-8"))
            with np.load(self.path/"cache"/f"{ident}.npz") as vectors:
                for kind, key in (("text", "chunks"), ("image", "images")):
                    if entry[key]:
                        rows[kind] += [dict(row, file=shown) for row in entry[key]]
                        matrices[kind].append(vectors[kind])
        joined = {k: np.concatenate(v) if v else None for k, v in matrices.items()}
        return rows["text"], joined["text"], rows["image"], joined["image"]


def merge_pictures(routes):
    """The pictures several recall routes found, each once, with the routes that found it."""
    found = {}
    for rank in range(max((len(rows) for _, rows in routes), default=0)):  # by rank: scores differ in scale
        for route, rows in routes:
            if rank < len(rows):
                row = found.setdefault(rows[rank]["thumb"], dict(rows[rank], kind="picture", routes={}))
                row["routes"][route] = rows[rank]["score"]  # each route scores on a scale of its own
    return list(found.values())


async def multimodal_search(api, target, query, picture, image_kind, usable):
    """Words or a picture against a multimodal library -> (one ranked list, ms of each step).

    Words: the multimodal model recalls text and pictures. A picture: the multimodal model
    and SigLIP2 each recall pictures. The multimodal reranker orders what was recalled;
    without it the routes are interleaved by rank."""
    chunks, text_matrix, pictures, image_matrix = target.load()
    ms, routes, texts = {}, [], []
    start = time.perf_counter()

    def lap(name):
        nonlocal start
        ms[name], start = round((time.perf_counter()-start)*1000, 1), time.perf_counter()

    asked = query if picture is None else dict(image=picture)
    if VL_EMBED in usable:
        vector = (await api.native[VL_EMBED].infer([asked]))[0]
        if picture is None:
            texts = [dict(row, kind="text")
                     for row in nearest(chunks, text_matrix, vector, RERANK_CANDIDATES)]
        routes.append(("VL", nearest(pictures, target.vl_vectors(), vector, RERANK_CANDIDATES)))
        lap("vl")
    if picture is not None and "image" in usable:
        vector = (await api.native[image_kind].infer([], [picture]))["image"][0]
        routes.append(("SigLIP2", nearest(pictures, image_matrix, vector, RERANK_CANDIDATES)))
        lap("image")
    found = merge_pictures(routes)
    found = [row for pair in itertools.zip_longest(texts, found) for row in pair if row]
    if VL_RERANK in usable and found:
        docs = [row["text"] if row["kind"] == "text" else dict(image=base64.b64encode(
            (target.path/"thumbs"/f"{row['thumb']}.full.jpg").read_bytes()).decode()) for row in found]
        ranked = await api.native[VL_RERANK].infer(asked, docs)
        found = [dict(found[i], recall=found[i]["score"], score=round(float(score), 4)) for i, score in ranked]
        lap("rerank")
    return found[:TOP_IMAGES], ms


def nearest(rows, matrix, vector, limit):
    import numpy as np
    if matrix is None:
        return []
    query = np.asarray(vector, dtype="float32")
    if query.shape != (matrix.shape[1],):
        raise InputError("查询向量与索引不一致，请重建 / Model changed, rebuild the library")
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = matrix @ query / np.where(norms == 0, 1, norms)
    order = np.argsort(-scores, kind="stable")[:limit]
    return [dict(rows[i], score=round(float(scores[i]), 4)) for i in order]


class Job:
    """One build as the server tracks it. It is also the build's cancel flag."""

    def __init__(self, lock, number):
        self.lock, self.number, self.id = lock, number, uuid.uuid4().hex
        self.state, self.event = "running", threading.Event()
        self.is_set, self.set, self.wait = self.event.is_set, self.event.set, self.event.wait

    def commit(self):
        """The point of no return: from here a cancel is refused."""
        with self.lock:
            if self.state != "running" or self.event.is_set():
                return False
            self.state = "committing"
            return True


class Builder:
    """The one build of this server: a thread, its progress and its job."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = dict(status="idle")
        self.job = None
        self.boot = uuid.uuid4().hex  # a page tells a restarted server from an old answer
        self.seq = self.jobs = self.list_ver = 0
        self.listing = threading.Lock()

    def view(self):
        """A snapshot and its number, taken together: a later number is never older."""
        with self.lock:
            state = dict(self.state)
            for key in ("failed", "skipped", "warnings", "errors", "error_log"):
                if key in state:
                    state[key] = list(state[key])
            activity = dict(state.pop("activity", {}))
            if self.job:
                state.update(id=self.job.id, job_seq=self.job.number)
                if state["status"] == "running":
                    state["status"] = self.job.state
            self.seq += 1
            state.update(seq=self.seq, boot=self.boot)
        running = state["status"] in ("running", "cancelling", "committing")
        now = time.monotonic()
        if running:
            state["elapsed_s"] = round(now-state["started"], 1)
        # also just after the end: writing the index is the last and a very short step
        state["active"] = [k for k, (calls, last) in activity.items() if calls or now-last < LAMP_HOLD]
        state.pop("started", None)
        state["ran"] = [k for k, (_, last) in activity.items() if last > float("-inf")]  # for the diagram
        return state

    def lists(self, collect):
        """The lists, one collection at a time and numbered, so a higher number is never older."""
        with self.listing:
            found = collect()
            self.list_ver += 1
            return dict(found, list_ver=self.list_ver, boot=self.boot)

    def cancel(self, ident):
        if not isinstance(ident, str) or not ident:
            raise InputError("缺少任务标识 / job_id required")
        with self.lock:
            job = self.job
            if not job or job.id != ident:
                raise Conflict("不是当前任务 / Not the current job")
            if job.state != "running":
                raise Conflict(dict(committing="正在发布，无法取消 / Publishing",
                                    cancelling="正在取消 / Already cancelling").get(job.state, "任务已结束 / Job has ended"))
            job.state = "cancelling"
            job.set()

    def start(self, name, work, finish, **shown):
        """work(progress, cancel) runs in its own thread and returns the final status."""
        progress = dict(shown, status="running", name=name, started=time.monotonic(), total=0, done=0)
        with self.lock:
            self.jobs += 1
            job = self.job = Job(self.lock, self.jobs)
            self.state = progress

        def run():
            status, message = "failed", ""
            try:
                status = work(progress, job)
            except Exception as exc:
                message = str(exc)[:300] or type(exc).__name__
            finally:
                # the job has ended before its slot is free for the next one
                with self.lock:
                    if status == "failed" and job.state == "cancelling":
                        status = "stopped"
                    progress.update(elapsed_s=round(time.monotonic()-progress["started"], 1), message=message,
                                    current="", status=status)
                    job.state = status
                finish()

        threading.Thread(target=run, daemon=True).start()


def libraries(base):
    rows = []
    for path in sorted(base.iterdir()) if base.is_dir() else []:
        try:
            Library(base, path.name)
        except InputError:
            continue
        if not path.is_dir():
            continue
        with STORE.lock:  # the generation is not reclaimed while its manifest is read
            published, gen, pending = status(path)
            manifest = manifest_of(path, gen or pending) if gen or pending else None
        if published == "broken":
            manifest = dict(name=path.name, dirs=[], total=0, chunks=0, images=0, complete=False, updated=0,
                            failed=[], signature={}, files={})
        if not manifest:
            continue
        state = ("broken" if published == "broken" else "unpublished" if published == "never"
                 else "pending" if pending else "ready")
        rows.append(dict({k: manifest[k] for k in ("name", "dirs", "total", "chunks", "images",
                                                   "complete", "updated", "failed", "signature")},
                         files=len(manifest["files"]), pipeline=manifest.get("pipeline", "light"),
                         impl=manifest.get("impl", "own"), ocr_used=manifest.get("ocr_used", True),
                         pdf=manifest.get("pdf", "text"), chunking=manifest.get("chunking", "paragraph"),
                         size=manifest.get("size", UNNAMED_SIZE), overlap=manifest.get("overlap", UNNAMED_OVERLAP),
                         state=state))
    return rows


def delete(base, name):
    library = Library(base, name)
    if not library.root.is_dir():
        raise InputError("资料库不存在 / Library not found")
    STORE.remove([library.root])


def clear(base):
    """Remove every library; the folders it was built from and the run records stay."""
    roots = [path for path in (base.iterdir() if base.is_dir() else []) if path.is_dir() and not path.is_symlink()]
    STORE.remove(roots)
    return len(roots)


def runs(path, limit=50):
    """The latest builds, newest first; a pinned one stays listed however old it is."""
    try:
        lines = path.read_text("utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for age, line in enumerate(reversed(lines)):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if age < limit or isinstance(record, dict) and record.get("pinned"):
            rows.append(record)
    return rows


def _edit_run(path, ts, edit):
    """Rewrite the record made at `ts`; edit() returns the new record, or None to drop it."""
    with RUNS_LOCK:
        try:
            lines = path.read_text("utf-8").splitlines()
        except OSError:
            lines = []
        kept, found = [], False
        for line in lines:
            try:
                record = json.loads(line)
                match = record["ts"] == ts
            except (ValueError, KeyError, TypeError):
                match = False  # a line this cannot read is left as it is
            if not match:
                kept.append(line)
                continue
            found, record = True, edit(record)
            if record is not None:
                kept.append(json.dumps(record, ensure_ascii=False))
        if not found:
            raise InputError("记录不存在 / No such record")
        part = path.with_suffix(".tmp")
        part.write_text("".join(line+"\n" for line in kept), "utf-8")
        part.replace(path)


def rename_run(path, ts, name):
    """Give one build record another name; the library it built keeps its own."""
    if not isinstance(name, str) or not 0 < len(name.strip()) <= 60:
        raise InputError("记录名称限 1–60 字 / Invalid name")
    _edit_run(path, ts, lambda record: dict(record, name=name.strip()))


def pin_run(path, ts, pinned):
    """Keep one build record at the top of the list, or let it go."""
    _edit_run(path, ts, lambda record: dict(record, pinned=pinned is True))


def delete_run(path, ts):
    """Drop one build record; the library it built and the source files stay."""
    _edit_run(path, ts, lambda record: None)


def presets(path):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return []


def save_preset(path, name, config, rename=None):
    """A named pipeline configuration shared by everyone who opens this machine's page."""
    if not isinstance(name, str) or not 0 < len(name.strip()) <= 60:
        raise InputError("配置名称限 1–60 字 / Invalid name")
    name = name.strip()
    if config is not None:
        route = config.get("route") if isinstance(config, dict) else None
        workers = config.get("workers") if isinstance(config, dict) else None
        if (not isinstance(route, dict) or set(config)-{"pdf", "chunking", "size", "overlap", "impl", "std", "deploy", "ocr", "services"} != {"route", "image", "workers", "pipeline"}
                or not valid_placements(config.get("services", []))
                or config.get("pdf", "text") not in PDF_MODES
                or config.get("impl", "own") not in IMPLS
                or config.get("std", "CPU") not in ("CPU", "UHD770", "B70")
                or config.get("deploy", "split") not in DEPLOYS
                and not (config.get("impl") == "none" and config.get("deploy") is None)
                or config.get("chunking", "paragraph") not in CHUNK_MODES
                or not valid_cut(config.get("size", UNNAMED_SIZE), config.get("overlap", UNNAMED_OVERLAP))
                or config["pipeline"] not in PIPELINES or len(route) > 20
                or not all(isinstance(v, str) and len(v) <= 100 for v in [*route, *route.values(), config["image"]])
                or workers is not None and not valid_workers(workers)):
            raise InputError("配置无效 / Invalid configuration")
        setup = ocr_setup(config) if "ocr" in config else dict(impl=config.get("impl", "official"))
        check_ocr(config["pipeline"], setup["impl"])
    rows = presets(path)
    if rename is not None:
        row = next((row for row in rows if row["name"] == name), None)
        if row is None or not isinstance(rename, str) or not 0 < len(rename.strip()) <= 60:
            raise InputError("配置不存在或名称无效 / Invalid rename")
        if row.get("pipeline") not in PIPELINES:
            raise InputError("旧配置只能删除 / An old configuration can only be deleted")
        if any(other["name"] == rename.strip() for other in rows if other is not row):
            raise InputError("已有同名配置 / Name already used")
        row["name"] = rename.strip()  # it keeps its place and settings
    at = next((i for i, row in enumerate(rows) if row["name"] == name), len(rows))
    if rename is None:
        if config is not None and at < len(rows) and rows[at].get("pipeline") not in PIPELINES:
            raise InputError("旧配置只能删除，请换一个名称 / An old configuration can only be deleted")
        rows[at:at+1] = [] if config is None else [dict(name=name, **config)]
    if len(rows) > 30:
        raise InputError("最多保存 30 个配置 / Too many presets")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    tmp.replace(path)
    return rows


def valid_workers(workers):
    return (isinstance(workers, dict) and set(workers) == {"ocr", "doc", "image"}
            and all(type(n) is int and n in (1, 2, 4) for n in workers.values()))


def valid_placements(rows):
    """[[service, device, card or None], ...]: what a configuration actually calls, and where."""
    return (isinstance(rows, list) and len(rows) <= 20
            and all(isinstance(r, list) and len(r) == 3 and all(isinstance(v, str) and len(v) <= 100 for v in r[:2])
                    and (r[2] is None or type(r[2]) is int and 0 <= r[2] < 16) for r in rows))


def publish(base, session):
    """Offer each library's text index to this browser session, next to its own indexes.

    The online chain searches it with the models of the library's pipeline."""
    wanted = set()
    for path in sorted(base.iterdir()) if base.is_dir() else []:
        try:
            Library(base, path.name)
            with STORE.read(path) as gen:  # held until the index is copied
                source = Library(base, path.name, gen)
                manifest = source.manifest()
                if not (manifest and manifest.get("doc_model") and (source.path/"index"/"manifest.json").is_file()):
                    continue
                version = manifest["updated"] if gen == LEGACY else gen
                ident = "lib-"+hashlib.sha1(f"{path.name}:{version}".encode()).hexdigest()[:16]
                wanted.add(ident)
                if ident in session.indexes:
                    continue
                shutil.copytree(source.path/"index", session.root/ident, dirs_exist_ok=True)
                if manifest.get("pipeline") == "multimodal":
                    # its words were embedded by the multimodal model; a Runtime build used to record BGE's name
                    copied = session.root/ident/"manifest.json"
                    state = json.loads(copied.read_text("utf-8"))
                    if state["model"] != vllm_pooling.MODELS[VL_EMBED][0]:
                        state["model"] = vllm_pooling.MODELS[VL_EMBED][0]
                        copied.write_text(json.dumps(state, ensure_ascii=False), "utf-8")
                session.index_specs[ident] = tuple(manifest["doc_model"])
                session.index_pipelines[ident] = manifest.get("pipeline", "light")
                session.indexes[ident] = path.name
        except InputError:
            continue
    for ident in [i for i in session.indexes if i.startswith("lib-") and i not in wanted]:
        session.indexes.pop(ident)
        session.index_specs.pop(ident, None)
        session.index_pipelines.pop(ident, None)
        shutil.rmtree(session.root/ident, ignore_errors=True)


def thumbnail(base, name, ident, gen):
    """One picture of the generation a search answered from."""
    library = Library(base, name)
    if not re.fullmatch(r"[0-9a-f]{16}-\d{1,5}", ident) or not gen:
        return None
    with STORE.read(library.root, gen):
        path = folder(library.root, gen)/"thumbs"/f"{ident}.jpg"
        return path.read_bytes() if path.is_file() else None
