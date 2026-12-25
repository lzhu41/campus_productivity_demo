"""Inputs of the single-model tests: one folder per category under testdata/, chosen by file name.

A file added to a folder shows up on the page; nothing else needs to change.
"""
import base64
import io
import json
from pathlib import Path
import wave

from ingest import InputError

ROOT = Path(__file__).with_name("testdata")
# role -> (folder, file used when none is chosen)
ROLES = {
    **{role: ("llm", "meeting_date.json") for role in ("plan", "terms", "answer")},
    "doc": ("embedding", "docs_8.json"),
    **{role: ("embedding", "query_1.json") for role in ("query_embedding", "vl_embedding", "vllm_embedding")},
    "rerank": ("rerank", "docs_10.json"),
    **{role: ("rerank", "docs_4.json") for role in ("vl_rerank", "vllm_rerank")},
    **{role: ("asr", "zh_10s.wav") for role in ("asr", "whisper")},
    "det": ("det", "notice_page.png"),
    "rec": ("rec", "line_zh.png"),
    **{role: ("match", "shapes.json") for role in ("siglip", "siglip_int8")},
}
SUFFIX = dict(llm=".json", embedding=".json", rerank=".json", match=".json", asr=".wav", det=".png", rec=".png")


def names(role):
    folder = ROLES[role][0]
    return sorted(p.name for p in (ROOT/folder).glob("*"+SUFFIX[folder]) if p.is_file())


def texts(value, limit=32):
    return (isinstance(value, list) and 0 < len(value) <= limit
            and all(isinstance(t, str) and 0 < len(t) <= 4000 for t in value))


def read(folder, path):
    """(value, one line saying what is in it, further facts)."""
    if folder == "asr":
        data = path.read_bytes()
        with wave.open(io.BytesIO(data)) as clip:
            if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (16000, 1, 2):
                raise ValueError("need 16 kHz mono PCM16")
            seconds = round(clip.getnframes()/16000, 2)
        if not 0 < seconds <= 30 or len(data) > 1000000:
            raise ValueError("clip longer than 30 s")
        return data, f"{seconds:.1f} s", dict(audio_s=seconds)
    if folder in ("det", "rec"):
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) > 4_000_000:
            raise ValueError("not a PNG, or too large")
        width, height = (int.from_bytes(data[at:at+4], "big") for at in (16, 20))
        return data, f"{width}×{height}", {}
    value = json.loads(path.read_text("utf-8"))
    if folder == "llm":
        if not texts([value["question"], value["evidence"]]):
            raise ValueError("question and evidence")
        return value, f"{len(value['question'])+len(value['evidence'])} 字", {}
    if folder == "embedding":
        if not texts(value["texts"]):
            raise ValueError("texts: 1-32")
        return value["texts"], f"{len(value['texts'])} 条 · {sum(map(len, value['texts']))} 字", {}
    if folder == "rerank":
        if not texts([value["query"]]) or not texts(value["documents"]):
            raise ValueError("query and 1-32 documents")
        return (value["query"], value["documents"]), f"{len(value['documents'])} 对", {}
    image = path.with_name(Path(value["image"]).name).read_bytes()
    if not texts([value["text"]]):
        raise ValueError("text and image")
    return (value["text"], base64.b64encode(image).decode()), "1 图 + 1 文", {}


def load(role, name=None):
    """The chosen input of a role. Only a name that the folder lists is accepted."""
    folder, default = ROLES[role]
    name = name or default
    if name not in names(role):
        raise InputError("测试输入不存在 / Unknown test input")
    try:
        value, detail, facts = read(folder, ROOT/folder/name)
    except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
        raise InputError(f"测试输入无法读取 / Bad test input: {name}") from exc
    return dict(name=name, value=value, spec=f"{name} · {detail}", **facts)


def listing():
    """What the page offers per role; a file that cannot be read is left out."""
    result = {}
    for role, (folder, default) in ROLES.items():
        files = []
        for name in names(role):
            try:
                files.append(dict(name=name, detail=read(folder, ROOT/folder/name)[1]))
            except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error):
                continue
        result[role] = dict(folder=folder, default=default, files=files)
    return result
