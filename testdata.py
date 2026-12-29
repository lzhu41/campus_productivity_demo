"""Inputs of the single-model tests: one folder per category under testdata/, chosen by file name.

A file added to a folder shows up on the page; nothing else needs to change. Files uploaded
on the page are kept apart, outside the code, so that a release does not remove them.
"""
import base64
import io
import json
from pathlib import Path
import re
import wave

from ingest import InputError

ROOT = Path(__file__).with_name("testdata")
UPLOADS = None  # <root>/private/testdata, set by the server
MAX_UPLOADS = 30  # per folder
# a plain file name: letters, digits, Chinese, space and ._-()
NAME = re.compile(r"(?!\.)[\w\u4e00-\u9fff .()\-]{1,60}\.(wav|png|json)")
# role -> (folder, file used when none is chosen)
ROLES = {
    **{role: ("llm", "meeting_date.json") for role in ("plan", "terms", "answer")},
    "doc": ("embedding", "docs_8.json"),
    **{role: ("embedding", "query_1.json") for role in ("query_embedding", "vl_embedding", "vllm_embedding", "vllm_vl_embedding")},
    "rerank": ("rerank", "docs_10.json"),
    **{role: ("rerank", "docs_4.json") for role in ("vl_rerank", "vllm_rerank", "vllm_vl_rerank")},
    **{role: ("asr", "zh_10s.wav") for role in ("asr", "whisper")},
    "det": ("det", "notice_page.png"),
    **{role: ("det", "notice_page.png") for role in ("std_doc_ori", "std_unwarp", "std_det", "ocr_std", "ocr_own", "ocr_vl", "ocr_vlov",
                                   "vllm_ocrvl", "ocrvl_ov")},
    **{role: ("rec", "line_zh.png") for role in ("std_line_ori", "std_rec")},
    "rec": ("rec", "line_zh.png"),
    **{role: ("match", "shapes.json") for role in ("siglip", "siglip_int8")},
}
SUFFIX = dict(llm=".json", embedding=".json", rerank=".json", match=".json", asr=".wav", det=".png", rec=".png")


def files(folder):
    """{name: path} of a folder; a file of the repository wins over an upload of the same name."""
    found = {}
    for root in (UPLOADS, ROOT):
        if root:
            found.update((p.name, p) for p in (root/folder).glob("*"+SUFFIX[folder]) if p.is_file())
    return found


def names(role):
    return sorted(files(ROLES[role][0]))


def path(role, name):
    """The file behind a listed name, or None."""
    return files(ROLES[role][0]).get(name)


def uploaded(role, name):
    found = path(role, name)
    return bool(found and UPLOADS and found.parent.parent == UPLOADS)


def upload(role, name, data):
    """Keep a file for a role, after reading it the way a test would. Returns the name to choose."""
    if role not in ROLES or not UPLOADS:
        raise InputError("不支持上传 / Upload unavailable")
    folder = ROLES[role][0]
    match = NAME.fullmatch(name)
    picture = folder == "match" and match and match[1] == "png"  # a picture for the match model
    if not match or "."+match[1] != SUFFIX[folder] and not picture:
        raise InputError(f"文件名或类型不对，需要 {SUFFIX[folder]} / Wrong name or type")
    target = UPLOADS/folder/name
    if (ROOT/folder/name).exists() or target.exists():
        raise InputError("同名文件已存在 / Name already used")
    if len(files(folder)) - len(list((ROOT/folder).glob("*"+SUFFIX[folder]))) >= MAX_UPLOADS:
        raise InputError("上传的文件已达上限，请先删除 / Upload limit")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    target.write_bytes(data)
    try:
        if picture:  # the test is a picture with a caption: write the caption beside it
            if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) > 4_000_000:
                raise ValueError("not a PNG, or too large")
            entry = target.with_suffix(".json")
            if entry.exists() or (ROOT/folder/entry.name).exists():
                raise ValueError("name used")
            entry.write_text(json.dumps(dict(text="a blue square with a green circle", image=name)), "utf-8")
            read(folder, entry)
            return entry.name
        read(folder, target)
    except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
        target.unlink(missing_ok=True)
        raise InputError("文件内容不符合要求 / Unreadable or out of range") from exc
    return name


def remove(role, name):
    """Only an upload can be removed."""
    if role not in ROLES or not uploaded(role, name):
        raise InputError("只能删除上传的文件 / Only uploads can be removed")
    target = path(role, name)
    if ROLES[role][0] == "match":
        try:
            picture = target.with_name(Path(json.loads(target.read_text("utf-8"))["image"]).name)
            picture.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    target.unlink()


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
    picture = Path(value["image"]).name
    beside = path.with_name(picture)
    image = (beside if beside.is_file() else ROOT/folder/picture).read_bytes()
    if not texts([value["text"]]):
        raise ValueError("text and image")
    return (value["text"], base64.b64encode(image).decode()), "1 图 + 1 文", {}


def picture():
    """The page of text that the Qwen3-VL tests add to their words."""
    return (ROOT/"det"/"notice_page.png").read_bytes()


def load(role, name=None):
    """The chosen input of a role. Only a name that the folder lists is accepted."""
    folder, default = ROLES[role]
    name = name or default
    if name not in names(role):
        raise InputError("测试输入不存在 / Unknown test input")
    try:
        value, detail, facts = read(folder, path(role, name))
    except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error) as exc:
        raise InputError(f"测试输入无法读取 / Bad test input: {name}") from exc
    return dict(name=name, value=value, spec=f"{name} · {detail}", **facts)


def listing():
    """What the page offers per role; a file that cannot be read is left out."""
    result = {}
    for role, (folder, default) in ROLES.items():
        entries = []
        for name in names(role):
            try:
                entries.append(dict(name=name, detail=read(folder, path(role, name))[1], uploaded=uploaded(role, name)))
            except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error):
                continue
        result[role] = dict(folder=folder, default=default, files=entries)
    return result
