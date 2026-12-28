"""Put what the platforms use into model_barn (run once on the hub host; safe to run again).

A folder that model_barn or zy/LLM already holds file for file is used as it is. Otherwise a new
model_barn entry is made; files that exist there already are hard links, not copies.
The machines named below only supply what the repository lacks. Writes barn.json.
"""
import collections
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

BARN, ZY = Path("/home/intel/lingyun/model_barn"), Path("/home/intel/zy/LLM")
HERE = Path(__file__).resolve().parent
STAGE = HERE/"bundle"/"repo"  # copies already brought to this host
APP = "lingyun/e2e_demo_for_solution/campus_productivity"  # on P1
P1, MID, BIG = "intel@10.239.89.51", "intel@10.239.89.33", "intel@10.239.89.47"
NOTES = {"MODEL_INFO.md", "SHA256SUMS", "README.md", ".gitattributes"}


def entry(target, host, source, name, precision, form):
    return dict(target=target, parts=[(host, source, "")], name=name, precision=precision, form=form)


def on_p1(target, name, precision, form, source=None):
    return entry(target, P1, source or f"{APP}/{target}", name, precision, form)


BASE = dict(target="models", name="Campus-base-BGE-Whisper-PPOCRv5", precision="fp16", form="OpenVINO-IR-OVMS",
            parts=[(P1, f"{APP}/models/{n}", n) for n in "embedding query rerank whisper det rec".split()])
ENTRIES = [BASE]
for folder, name, precision in (
        ("ppocrv5_server", "PP-OCRv5-server", "fp16"), ("ppocrv5_mobile_int8", "PP-OCRv5-mobile", "int8"),
        ("ppocrv5_server_int8", "PP-OCRv5-server", "int8"), ("official_ocr", "PaddleOCR-pipeline-graphs", "fp32"),
        ("siglip2", "SigLIP2-base", "fp16"), ("siglip2_int8", "SigLIP2-base", "int8"),
        ("qwen3vl_embedding", "Qwen3-VL-Embedding-2B", "int8"), ("qwen3vl_reranker", "Qwen3-VL-Reranker-2B", "int8"),
        ("whisper_int8", "whisper-large-v3-turbo", "int8")):
    ENTRIES.append(on_p1(f"models_extra/{folder}", name, precision, "OpenVINO-IR-OVMS"))
ENTRIES.append(on_p1("official", "PaddleOCR-official-PP-OCRv5", "fp32", "Paddle+ONNX", "lingyun/official_ocr"))
for name in ("bge-large-zh-v1.5", "bge-reranker-large", "bge-reranker-base"):
    ENTRIES.append(on_p1(f"models_genai/{name}", name, "fp16+int8", "OpenVINO-GenAI", f"lingyun/corecl/models_genai/{name}"))
ENTRIES += [on_p1("private/paddleocr-vl", "PaddleOCR-VL-1.8-pipelines", "fp16", "OpenVINO-IR"),
            on_p1("private/tts", "sherpa-onnx-tts", "fp32", "ONNX"),
            on_p1("models/paddleocr-vl", "PaddleOCR-VL-1.8-layout", "fp16", "OpenVINO-IR")]
for name in ("bge-large-zh-v1.5", "bge-reranker-large", "PaddleOCR-VL-1.8-0.9B", "Qwen3-VL-Embedding-2B",
             "Qwen3-VL-Reranker-2B"):
    ENTRIES.append(on_p1(f"models/vllm/{name}", name, "bf16", "safetensors"))
ENTRIES += [on_p1("models/Qwen3.6-35B-A3B-AWQ", "Qwen3.6-35B-A3B", "awq-int4", "safetensors"),
            on_p1("models/qwen4-35b-a3b-bline", "Qwen4-35B-A3B-BLine", "int4", "safetensors"),
            entry("models/llm/qwen3.5-9b-int4", MID, "campus_demo/models/llm/qwen3.5-9b-int4", "Qwen3.5-9B", "int4", "OpenVINO-IR-OVMS"),
            entry("models/llm/qwen3.5-9b-int8", MID, "campus_demo/models/llm/qwen3.5-9b-int8", "Qwen3.5-9B", "int8", "OpenVINO-IR-OVMS"),
            entry("models/llm/qwen4-35b-a3b-int4", BIG, "campus_demo/models/llm/qwen4-35b-a3b-int4", "Qwen4-35B-A3B", "int4", "OpenVINO-IR-OVMS"),
            entry("models/uhd/llm", BIG, "campus_demo/models/uhd/llm", "Qwen3.6-35B-A3B-iGPU", "int4", "OpenVINO-IR-OVMS")]

# These carry their own Python environment: copied as a whole tree, so that symlinks stay symlinks.
TREES = {"official", "private/paddleocr-vl", "private/tts"}

known = {}  # local path -> sha256


def sha(path):
    if path not in known:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                digest.update(block)
        known[path] = digest.hexdigest()
    return known[path]


def remote(host, command):
    return subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", host, command], capture_output=True,
                          text=True, check=True).stdout


def listing(item):
    """relative path -> (sha256, size, where it can be read)"""
    files = {}
    staged = STAGE/item["target"]
    for host, source, sub in item["parts"]:
        local = staged/sub if sub else staged
        if item["target"] != "models" and local.is_dir() or sub and local.is_dir():
            for path in local.rglob("*"):
                if path.is_file():
                    name = str(Path(sub)/path.relative_to(local))
                    files[name] = (sha(str(path)), path.stat().st_size, str(path))
            continue
        out = remote(host, f"cd {shlex.quote(source)} && find -L . -type f -print0 | xargs -0 stat -L -c '%s %n' && echo --- "
                           "&& find -L . -type f -print0 | xargs -0 sha256sum")
        sizes, sums = out.split("---\n")
        size = {line.split(" ", 1)[1]: int(line.split(" ", 1)[0]) for line in sizes.splitlines()}
        for line in sums.splitlines():
            digest, path = line.split("  ", 1)
            files[str(Path(sub)/path)] = (digest, size[path], (host, f"{source}/{path[2:]}"))
    if item["target"] == "models":  # the small files that go with the basic models
        extra = "inference.yml synthetic.wav synthetic.png $(find uhd -maxdepth 3 ! -path 'uhd/llm*' \\( -name graph.pbtxt -o -name '*.json' \\))"
        out = remote(P1, f"cd {APP}/models && for f in {extra}; do stat -c %s $f | tr '\\n' ' '; sha256sum $f; done")
        for line in out.splitlines():
            size, digest, path = line.split()
            files[path] = (digest, int(size), (P1, f"{APP}/models/{path}"))
    return files


def copy_tree(item):
    host, source, _ = item["parts"][0]
    partial = BARN/f".{item['name']}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    pack = subprocess.Popen(["ssh", "-n", "-o", "BatchMode=yes", host, f"tar -C {shlex.quote(source)} -cf - ."],
                            stdout=subprocess.PIPE)
    subprocess.run(["tar", "-C", str(partial), "-xf", "-"], stdin=pack.stdout, check=True)
    if pack.wait():
        raise SystemExit(f"{source}: 拷贝失败")
    files = [p for p in partial.rglob("*") if p.is_file() and not p.is_symlink()]
    total = sum(p.stat().st_size for p in files)
    folder = BARN/(f"{item['name']}__{item['precision']}__campus-deploy__{item['form']}__{total/1e9:.1f}GB")
    (partial/"SHA256SUMS").write_text("".join(f"{sha(str(p))}  {p.relative_to(partial)}\n" for p in sorted(files)))
    (partial/"MODEL_INFO.md").write_text(
        f"# {item['name']} {item['precision']}\n\n- 用途：Campus Productivity Demo 部署到平台的 `{item['target']}`（含 Python 运行环境）\n"
        f"- 原位置：{host.split('@')[1]}:{source}\n- 入库时间：{time.strftime('%Y-%m-%d')}\n- 文件 {len(files)} 个\n")
    partial.rename(folder)
    return folder


def candidates():
    by_size = collections.defaultdict(list)
    for root in (BARN, ZY):
        for base, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                path = os.path.join(base, name)
                if not os.path.islink(path):
                    by_size[os.path.getsize(path)].append(path)
    return by_size


def same_folder(files, found):
    """An existing folder that holds exactly these files, or None."""
    big = max(files, key=lambda name: files[name][1])
    for path in found.get(big, ()):
        folder = path[:-len(big)-1] if path.endswith("/"+big) else None
        if not folder:
            continue
        there = {os.path.relpath(os.path.join(b, n), folder) for b, _, names in os.walk(folder) for n in names}
        if {n for n in there if os.path.basename(n) not in NOTES} == {n for n in files if os.path.basename(n) not in NOTES} \
                and all(os.path.getsize(f"{folder}/{n}") == files[n][1] and sha(f"{folder}/{n}") == files[n][0]
                        for n in files if os.path.basename(n) not in NOTES):
            return folder
    return None


def fetch(where, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(where, str):
        try:
            os.link(where, target)
        except OSError:
            shutil.copyfile(where, target)
        return
    host, path = where
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{host}:{path}", str(target)], check=True)


result = json.loads((HERE/"barn.json").read_text()) if (HERE/"barn.json").is_file() else {}
for item in ENTRIES:
    if item["target"] in result and Path(result[item["target"]]).is_dir():
        continue
    if item["target"] in TREES:
        folder = copy_tree(item)
        print(f"{item['target']}: 新增 {folder.name}", flush=True)
        result[item["target"]] = str(folder)
        (HERE/"barn.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        continue
    files = listing(item)
    by_size = candidates()
    found = {name: [p for p in by_size.get(size, ()) if sha(p) == digest]
             for name, (digest, size, _) in files.items() if size > 4096}
    folder = same_folder(files, found)
    if folder:
        print(f"{item['target']}: 已有 {folder}", flush=True)
    else:
        total = sum(size for _, size, _ in files.values())
        folder = BARN/(f"{item['name']}__{item['precision']}__campus-deploy__{item['form']}__{total/1e9:.1f}GB")
        partial = BARN/("."+folder.name+".partial")
        shutil.rmtree(partial, ignore_errors=True)
        linked = 0
        for name, (digest, size, where) in files.items():
            local = found.get(name) or ([where] if isinstance(where, str) else [])
            linked += bool(found.get(name))
            fetch(local[0] if local else where, partial/name)
            if not local:
                known[str(partial/name)] = digest
            elif sha(local[0]) != digest:
                raise SystemExit(f"{name}: 内容对不上")
        (partial/"SHA256SUMS").write_text("".join(f"{d}  {os.path.normpath(n)}\n" for n, (d, _, _) in sorted(files.items())))
        sources = "、".join(sorted({f"{h.split('@')[1]}:{s}" for h, s, _ in item["parts"]}))
        (partial/"MODEL_INFO.md").write_text(
            f"# {item['name']} {item['precision']}\n\n- 用途：Campus Productivity Demo 部署到平台的 `{item['target']}`\n"
            f"- 原位置：{sources}\n- 入库时间：{time.strftime('%Y-%m-%d')}\n- 文件 {len(files)} 个，其中 {linked} 个与仓库已有文件相同（硬链接）\n")
        partial.rename(folder)
        print(f"{item['target']}: 新增 {folder.name}（{linked}/{len(files)} 个文件已有）", flush=True)
    result[item["target"]] = str(folder)
    (HERE/"barn.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("完成", flush=True)
