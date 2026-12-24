"""Bounded, page-aware uploads. Client labels never become local paths."""
import asyncio
import base64
import binascii
import os
import re
import subprocess
import tempfile
from datetime import date
from pathlib import Path

from campus import persist, split_text, stage


class InputError(ValueError):
    pass


def decode_files(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 4:
        raise InputError("请选择 1–4 个文件 / Choose 1–4 files")
    files = {}
    total = 0
    for item in items:
        if not isinstance(item, dict) or set(item) != {"name", "data"}:
            raise InputError("文件字段无效 / Invalid file fields")
        name = item["name"]
        if (not isinstance(name, str) or not re.fullmatch(r"[\w -][\w .()-]{0,86}\.(?:txt|md|pdf|png|jpe?g)", name, re.I)
                or name in files or not isinstance(item["data"], str)):
            raise InputError("文件名、格式或重名错误 / Invalid or duplicate filename")
        try:
            body = base64.b64decode(item["data"], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise InputError("文件编码错误 / Invalid encoding") from exc
        total += len(body)
        if not body or total > 4 * 1024**2:
            raise InputError("空文件或总计超过 4 MiB / Empty or oversized input")
        files[name] = body
    return files


def poppler(cwd, *cmd):
    output = cwd / "result"
    try:
        with output.open("wb") as sink:
            subprocess.run(["prlimit", "--as=536870912", "--cpu=8", "--fsize=8388608",
                            "--", *cmd], cwd=cwd, stdin=subprocess.DEVNULL, stdout=sink,
                           stderr=subprocess.DEVNULL, timeout=12, check=True,
                           env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(cwd)})
        return output.read_bytes()
    except (OSError, subprocess.SubprocessError) as exc:
        raise InputError("PDF 无法处理：检查加密、大小及 Poppler / PDF processing failed") from exc


def parse(files, root, trace):
    pages = []
    for number, (name, body) in enumerate(files.items()):
        trace.check()
        ext = Path(name).suffix.lower()
        path = root / f"input{number}{ext}"
        if ext in (".txt", ".md"):
            try:
                text = body.decode("utf-8-sig").strip()
            except UnicodeError as exc:
                raise InputError("请使用 UTF-8 / UTF-8 required") from exc
            if not text or "\x00" in text:
                raise InputError("空白或非文本 / No readable text")
            pages.append([name, 1, text, None])
        elif ext == ".pdf":
            if not body.startswith(b"%PDF-"):
                raise InputError("无效 PDF / Invalid PDF")
            path.write_bytes(body)
            info = poppler(root, "pdfinfo", path.name)
            match = re.search(rb"(?m)^Pages:\s+(\d+)", info)
            if not match or not 1 <= int(match[1]) <= 12-len(pages):
                raise InputError("最多 12 页 / Maximum 12 pages")
            for page in range(1, int(match[1])+1):
                trace.check()
                bounds = ["-f", str(page), "-l", str(page)]
                text = poppler(root, "pdftotext", *bounds, "-enc", "UTF-8", path.name, "-").decode().strip()
                image = None
                if not text:
                    image = root / f"page{number}-{page}.png"
                    poppler(root, "pdftoppm", *bounds, "-scale-to", "1600", "-singlefile",
                            "-png", path.name, image.stem)
                pages.append([name, page, text, image])
        else:
            magic = b"\x89PNG\r\n\x1a\n" if ext == ".png" else b"\xff\xd8\xff"
            if not body.startswith(magic):
                raise InputError("图像格式不符 / Invalid image")
            path.write_bytes(body)
            pages.append([name, 1, "", path])
        if len(pages) > 12 or sum(len(p[2]) for p in pages) > 80000:
            raise InputError("超过 12 页或 8 万字 / Page or text limit")
        trace.counts.update(parse=len(pages), files=number+1)
    return pages


async def ingest(files, store, api, trace):
    with tempfile.TemporaryDirectory() as tmp:
        with stage(trace, "parse"):
            pages = await asyncio.to_thread(parse, files, Path(tmp), trace)
        if any(p[3] for p in pages):
            with stage(trace, "ocr"):
                if not getattr(api, "config", {}).get("ocr", {}).get("det"):
                    raise InputError("未配置 OCR / Configure OCR")
                os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "12000000")
                from ocr import recognize
                for p in pages:
                    if p[3]:
                        trace.check()
                        p[2] = await asyncio.to_thread(recognize, p[3], api.config["ocr"], trace)
                        trace.counts["ocr"] = trace.counts.get("ocr", 0)+1
        else:
            trace.skipped.update(("ocr", "det", "rec"))
        with stage(trace, "chunk"):
            docs = []
            for name, page, text, _ in pages:
                for d in split_text(text, name, "upload", date.today().isoformat()):
                    docs.append(dict(d, page=page))
                    if len(docs) > 256:
                        raise InputError("超过 256 块 / Chunk limit")
            if not docs:
                raise InputError("未识别文字 / No text recognized")
            trace.counts["chunk"] = len(docs)
        return await persist(docs, store, api, trace)
