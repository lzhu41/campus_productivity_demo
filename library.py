"""Dataset libraries built from folders on the test machine.

One pipeline, routed by content: text is chunked; PDF pages give their text or, when
scanned, go through OCR; pictures (files, scanned pages, figures inside PDFs) go to OCR
and to the image model. Two indexes come out: text vectors (the document embedding
model) and image vectors (SigLIP2), which live in different spaces.

Every file is cached on its own, so a cancelled or repeated build redoes only what is
new or changed.
"""
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

from campus import split_text
from ingest import InputError, poppler

TYPES = {".txt": "text", ".md": "text", ".pdf": "pdf", ".png": "image", ".jpg": "image", ".jpeg": "image"}
SAMPLES = Path("samples/library")
NAME = re.compile(r"[\w-][\w .-]{0,39}")
MAX_FILES, MAX_BYTES, MAX_PAGES, MAX_CHUNKS = 5000, 50*1024**2, 500, 4000
MIN_FIGURE, MAX_FIGURES = 100, 20  # pixels, per page; smaller pictures are logos and rules
TOP_TEXT, TOP_IMAGES = 8, 12
IMAGE_KINDS = ("siglip", "siglip_int8")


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
        counts = dict(text=0, pdf=0, image=0, other=0)
        for path in walk(folder):
            counts[TYPES.get(path.suffix.lower(), "other")] += 1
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
            elif not 0 < path.stat().st_size <= MAX_BYTES:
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


def read_text(image, work, config):
    """OCR of one picture; large ones are reduced first, the detector works at 960 anyway."""
    import cv2
    from ocr import recognize
    scale = 1920 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    path = work / "ocr.png"
    cv2.imwrite(str(path), image)
    return recognize(path, config)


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


def extract(path, work, ocr_config, check, warn):
    """One file -> ([(page, text)], [(page, origin, picture as BGR array)])."""
    texts, pictures = [], []

    def recognise(page, image):
        try:
            text = read_text(image, work, ocr_config).strip()
        except (ValueError, RuntimeError, OSError) as exc:
            warn(f"第 {page} 页 OCR 失败 / OCR failed: {exc}")
            return
        # a photo without writing still yields stray marks such as "T" or "-"
        text = "\n".join(line for line in text.splitlines() if sum(c.isalnum() for c in line) >= 2)
        if text:
            texts.append((page, text))

    kind = TYPES[path.suffix.lower()]
    if kind == "text":
        try:
            text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").strip()
        except UnicodeError:
            raise InputError("不是 UTF-8 文本 / Not UTF-8") from None
        if not text or "\x00" in text:
            raise InputError("空白或非文本 / No readable text")
        texts.append((1, text))
    elif kind == "image":
        image = decode(path)
        pictures.append((1, "file", image))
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
            bounds = ["-f", str(page), "-l", str(page)]
            text = poppler(work, "pdftotext", *bounds, "-enc", "UTF-8", str(path), "-").decode("utf-8", "replace").strip()
            if text:
                texts.append((page, text))
                try:
                    for figure in figures(path, page, work):
                        image = decode(figure)
                        pictures.append((page, "figure", image))
                        recognise(page, image)
                except InputError as exc:
                    warn(f"第 {page} 页插图未提取 / Figures skipped: {exc}")
            else:
                poppler(work, "pdftoppm", *bounds, "-scale-to", "1600", "-singlefile", "-png", str(path), "scan")
                image = decode(work / "scan.png")
                pictures.append((page, "scan", image))
                recognise(page, image)
    return texts, pictures


class Stopped(Exception):
    pass


class Library:
    """One directory under private/libraries/: manifest, per-file cache and thumbnails."""

    def __init__(self, base, name):
        if not isinstance(name, str) or not NAME.fullmatch(name) or name.endswith((".", " ")):
            raise InputError("名称限 40 字内的文字、数字、空格、-、_、. / Invalid name")
        self.name, self.path = name, base / name

    def manifest(self):
        try:
            return json.loads((self.path/"manifest.json").read_text("utf-8"))
        except (OSError, ValueError):
            return None

    def write(self, path, data):
        tmp = path.with_name(path.name+".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def cached(self, ident, key, signature):
        try:
            entry = json.loads((self.path/"cache"/f"{ident}.json").read_text("utf-8"))
        except (OSError, ValueError):
            return None
        complete = (self.path/"cache"/f"{ident}.npz").is_file()
        return entry if complete and entry["key"] == key and entry["signature"] == signature else None

    async def build(self, files, skipped, dirs, signature, api, image_kind, progress, cancel, healthy):
        """signature names the models; a change redoes every file. progress is a shared dict."""
        import numpy as np
        for sub in ("cache", "thumbs"):
            (self.path/sub).mkdir(parents=True, exist_ok=True)
        ocr_config = api.config.get("ocr", {})
        done, failed, today = {}, [], date.today().isoformat()
        progress.update(total=len(files), done=0, reused=0, chunks=0, images=0, failed=failed,
                        skipped=skipped[:200], skipped_count=len(skipped), warnings=[])

        def check():
            if cancel.is_set():
                raise Stopped

        async def one(shown, path, ident, key, work):
            warnings = []
            texts, pictures = await asyncio.to_thread(extract, path, work, ocr_config, check, warnings.append)
            chunks = []
            for page, text in texts:
                for row in split_text(text, shown, "library", today):
                    chunks.append(dict(page=page, chunk=len(chunks)+1, text=row["text"]))
            if len(chunks) > MAX_CHUNKS:
                warnings.append(f"仅保留前 {MAX_CHUNKS:,} 块 / Chunk limit")
                del chunks[MAX_CHUNKS:]
            if not chunks and not pictures:
                raise InputError("没有可索引的内容 / Nothing to index")
            text_rows, image_rows, images = [], [], []
            for start in range(0, len(chunks), 8):
                check()
                text_rows += await api.embed("doc", [c["text"] for c in chunks[start:start+8]])
            for start in range(0, len(pictures), 8):
                check()
                batch = pictures[start:start+8]
                data = [base64.b64encode(encode(image, 448, 95)).decode() for _, _, image in batch]
                image_rows += (await api.native[image_kind].infer([], data))["image"]
                for offset, (page, origin, image) in enumerate(batch, start):
                    thumb = f"{ident}-{offset}"
                    (self.path/"thumbs"/f"{thumb}.jpg").write_bytes(encode(image, 240, 80))
                    images.append(dict(page=page, origin=origin, thumb=thumb))
            np.savez(self.path/"cache"/f"{ident}.npz",
                     text=np.asarray(text_rows, dtype="float32"), image=np.asarray(image_rows, dtype="float32"))
            entry = dict(file=shown, key=key, signature=signature, chunks=chunks, images=images, warnings=warnings)
            self.write(self.path/"cache"/f"{ident}.json", json.dumps(entry, ensure_ascii=False).encode())
            return entry

        status = "done"
        with tempfile.TemporaryDirectory() as tmp:
            try:
                for shown, path in files.items():
                    check()
                    progress["current"] = shown
                    ident = hashlib.sha1(shown.encode()).hexdigest()[:16]
                    try:
                        info = path.stat()
                        key = [info.st_size, info.st_mtime_ns]
                        entry = self.cached(ident, key, signature)
                        if entry:
                            progress["reused"] += 1
                        else:
                            entry = await one(shown, path, ident, key, Path(tmp))
                    except Stopped:
                        raise
                    except Exception as exc:  # one bad file must not end the batch
                        await healthy()  # but a service that went away must
                        failed.append(dict(file=shown, reason=str(exc)[:200] or type(exc).__name__))
                    else:
                        done[ident] = shown
                        progress["chunks"] += len(entry["chunks"])
                        progress["images"] += len(entry["images"])
                        progress["warnings"] += [dict(file=shown, reason=w) for w in entry["warnings"]][:20]
                        del progress["warnings"][200:]
                    progress["done"] += 1
            except Stopped:
                status = "stopped"
        manifest = dict(name=self.name, dirs=dirs, signature=signature, files=done, total=len(files),
                        chunks=progress["chunks"], images=progress["images"], failed=failed[:200],
                        skipped_count=len(skipped), complete=status == "done", updated=int(time.time()*1000))
        self.write(self.path/"manifest.json", json.dumps(manifest, ensure_ascii=False).encode())
        if status == "done":
            self.prune(done)
        return status

    def prune(self, keep):
        """Drop what belongs to files that left the folders."""
        for path in [*(self.path/"cache").iterdir(), *(self.path/"thumbs").iterdir()]:
            if path.name[:16] not in keep:
                path.unlink(missing_ok=True)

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


class Builder:
    """The one build of this server: a thread, its progress and its cancel flag."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.state = dict(status="idle")

    def view(self):
        with self.lock:
            state = dict(self.state)
        for key in ("failed", "skipped", "warnings"):
            if key in state:
                state[key] = list(state[key])
        if state["status"] == "running":
            state["elapsed_s"] = round(time.monotonic()-state["started"], 1)
        state.pop("started", None)
        return state

    def start(self, name, work, finish):
        """work(progress, cancel) runs in its own thread and returns the final status."""
        self.cancel.clear()
        progress = dict(status="running", name=name, started=time.monotonic(), total=0, done=0)
        with self.lock:
            self.state = progress

        def run():
            try:
                status, message = work(progress, self.cancel), ""
            except Exception as exc:
                status, message = "failed", str(exc)[:300] or type(exc).__name__
            finally:
                finish()
            progress.update(elapsed_s=round(time.monotonic()-progress["started"], 1), message=message,
                            current="", status=status)

        threading.Thread(target=run, daemon=True).start()


def libraries(base):
    rows = []
    for path in sorted(base.iterdir()) if base.is_dir() else []:
        try:
            manifest = Library(base, path.name).manifest()
        except InputError:
            continue
        if manifest:
            rows.append(dict({k: manifest[k] for k in ("name", "dirs", "total", "chunks", "images",
                                                       "complete", "updated", "failed", "signature")},
                             files=len(manifest["files"])))
    return rows


def delete(base, name):
    library = Library(base, name)
    if not library.manifest():
        raise InputError("资料库不存在 / Library not found")
    shutil.rmtree(library.path)


def thumbnail(base, name, ident):
    library = Library(base, name)
    if not re.fullmatch(r"[0-9a-f]{16}-\d{1,5}", ident):
        return None
    path = library.path/"thumbs"/f"{ident}.jpg"
    return path.read_bytes() if path.is_file() else None
