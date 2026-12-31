"""Deploy the workbench to another Intel machine. Runs on the hub host (cifa).

Models come from the model repository on this host (model_barn; barn.json says which folder
is which), images from deploy/bundle/images; the target is reached with the hub's SSH key. The only thing
taken from another platform is P1's library data sets (datasets/), copied once when the target lacks them.
Safe to run again: code is replaced, models already present are kept.
"""
import argparse
import json
import os
import igpu_llm
import bline
import model_catalog
import shlex
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
# The one platform that was set up by hand: its folders are in other places.
HAND_BUILT = "intel@10.239.89.51"
HAND_ROOT = "/home/intel/lingyun/e2e_demo_for_solution/campus_productivity"
HAND_ELSEWHERE = {"official": "/home/intel/lingyun/official_ocr",
                  "models_genai": "/home/intel/lingyun/corecl/models_genai"}
BIND = "10.112.106.87"  # where the hub host publishes platform pages
DEST = "campus_demo"    # under the target user's home
OVMS = "openvino/model_server:2026.5.0-gpu"
OVMS_ID = "sha256:9b750a5cc0cf23190830bdfb6b5ad07997b6cb69a42bf8d2e774cbaaa1d1588f"
LLM_PORT = 39127
PACKAGES = ("openvino==2026.5.1 openvino-genai==2026.5.1.0 openvino-tokenizers==2026.5.1.0 "
            "numpy faiss-cpu httpx opencv-python-headless pyyaml tokenizers==0.23.3")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15"]
CONFIG = """# 由 provision.py 生成。回答模型在本机运行：有 B70 用 B70，否则见 README。
[doc]
device = "CPU"
model = "bge-large-zh-v1.5"
url = "http://127.0.0.1:39121/v3/embeddings"

[query]
device = "CPU"
model = "bge-large-zh-v1.5"
url = "http://127.0.0.1:39122/v3/embeddings"
prefix = "为这个句子生成表示以用于检索相关文章："

[rerank]
device = "CPU"
model = "bge-reranker-large"
url = "http://127.0.0.1:39123/v3/rerank"

[asr]
device = "CPU"
model = "whisper-large-v3-turbo"
url = "http://127.0.0.1:39124/v3/audio/transcriptions"

[llm]
device = "B70"
model = "Qwen3.6-35B-A3B-AWQ"
stream = true
url = "http://127.0.0.1:39127/v1/chat/completions"

[ocr]
model = "PP-OCRv5"
det = "http://127.0.0.1:39125/v2/models/ppocrv5_det/infer"
rec = "http://127.0.0.1:39126/v2/models/ppocrv5_rec/infer"
charset = "../models/inference.yml"
"""


class Failed(Exception):
    pass


def step(text):
    print("== "+text, flush=True)


def run(host, script, timeout=900):
    """Run a bash script on a machine; returns stdout."""
    result = subprocess.run([*SSH, host, "bash -s"], input="set -euo pipefail\n"+script,
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise Failed((result.stderr or result.stdout).strip()[-600:])
    return result.stdout


def stream(source, sink, timeout=3600):
    """Pipe one command into another; each is an argv list."""
    first = subprocess.Popen(source, stdout=subprocess.PIPE)
    second = subprocess.run(sink, stdin=first.stdout, capture_output=True, timeout=timeout)
    first.stdout.close()
    if first.wait(timeout=60) or second.returncode:
        raise Failed("Transfer failed: "+second.stderr.decode(errors="replace")[-600:])


# What build_bundle.sh (packages) and collect_models.sh (images) made on this host.
BUNDLE = Path(os.environ.get("CAMPUS_BUNDLE") or HERE.parent/"deploy"/"bundle")
# platform folder -> its folder in model_barn (or zy/LLM), written by deploy/fill_barn.py
BARN = json.loads((HERE/"barn.json").read_text("utf-8")) if (HERE/"barn.json").is_file() else {}
NOTES = ("MODEL_INFO.md", "SHA256SUMS")  # the repository's own records, not part of a model


def missing(host):
    """What setup_host.sh would install or change on the target; empty when it is ready."""
    script = (HERE/"deploy"/"setup_host.sh").read_text("utf-8")
    return run(host, "set -- check $(id -un)\n"+script).split()


def as_root(host, command, password, timeout=3600):
    """sudo on the target. The password goes to sudo's stdin only and is never written down."""
    result = subprocess.run([*SSH, host, "sudo -S -p '' "+command], input=(password or "")+"\n",
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise Failed("sudo 执行失败: "+(result.stderr or result.stdout).strip()[-600:])
    return result.stdout


def reboot(host, password, wait=900):
    boot = "cat /proc/sys/kernel/random/boot_id"
    before = run(host, boot).strip()
    step("重启目标机器以启用新内核")
    as_root(host, "systemd-run --on-active=3 systemctl reboot", password, 60)
    end = time.monotonic()+wait
    while time.monotonic() < end:
        time.sleep(15)
        try:
            if run(host, boot, timeout=30).strip() != before:
                return
        except (Failed, subprocess.SubprocessError):
            pass
    raise Failed("重启后一直连不上目标机器")


def prepare_host(host, password):
    """Install whatever the machine lacks, from the bundle, rebooting when a new kernel needs it."""
    step("检查系统与驱动")
    need = missing(host)
    if not need:
        return
    if "unsupported-os" in need:
        raise Failed("只支持 Ubuntu 24.04")
    step("需要安装或配置: "+" ".join(need))
    if password is None and run(host, "sudo -n true 2>/dev/null && echo yes || true").strip() != "yes":
        raise Failed("需要 sudo 权限：请在添加平台时填写密码")
    folder = run(host, "echo $HOME").strip()+"/"+DEST+"/setup"
    run(host, f"mkdir -p {folder}")
    stream(["tar", "-C", str(HERE/"deploy"), "-cf", "-", "setup_host.sh"], [*SSH, host, f"tar -C {folder} -xf -"])
    debs = ""
    if (BUNDLE/"built").is_file():  # written last by build_bundle.sh
        step("复制离线安装包")
        stream(["tar", "-C", str(BUNDLE), "-cf", "-", "debs"], [*SSH, host, f"tar -C {folder} -xf -"])
        debs = f"{folder}/debs"
    user = run(host, "id -un").strip()
    step("安装驱动和依赖")
    output = as_root(host, f"bash {folder}/setup_host.sh apply {user} {debs}", password)
    print(output.strip(), flush=True)
    if "REBOOT" in output.split():
        reboot(host, password)
        if missing(host):  # perf and the like belong to the kernel that is running now
            print(as_root(host, f"bash {folder}/setup_host.sh apply {user} {debs}", password).strip(), flush=True)
    left = missing(host)
    hard = [item for item in left if item not in ("perf", "linger", "perf-access")]
    if hard:
        raise Failed("安装后仍缺少: "+" ".join(hard))
    if left:
        print("警告: 未能配置 "+" ".join(left), flush=True)
    run(host, f"rm -rf {folder}/debs")


def install_python(host, root):
    step("安装 Python 依赖")
    source = ""
    if (BUNDLE/"built").is_file():
        run(host, f"mkdir -p {root}/setup")
        stream(["tar", "-C", str(BUNDLE), "-cf", "-", "wheels"], [*SSH, host, f"tar -C {root}/setup -xf -"])
        source = f"--no-index --find-links {root}/setup/wheels"
    run(host, f"""
set -a; . /etc/environment; set +a
[[ -x {root}/.venv/bin/python ]] || python3 -m venv {root}/.venv
{root}/.venv/bin/pip install -q --no-cache-dir --timeout 90 {source} {PACKAGES}
rm -rf {root}/setup/wheels
""", timeout=1800)


def exists(host, path):
    return run(host, f"test -e {path} && echo yes || true").strip() == "yes"


def send(command, host, target):
    """Stream what `command` writes on this host into the folder `target` of the platform."""
    stream(command, [*SSH, host, f"tar -C {target} -xf -"])


def place(root, target):
    """Where a repository folder belongs on the platform whose application folder is `root`."""
    head, _, rest = target.partition("/")
    if root == HAND_ROOT and head in HAND_ELSEWHERE:
        return HAND_ELSEWHERE[head]+("/"+rest if rest else "")
    return f"{root}/{target}"


def pack(name, *what):
    """tar of the repository folder that serves the platform folder `name`."""
    if name not in BARN or not Path(BARN[name]).is_dir():
        raise Failed("模型仓库里缺少 "+name)
    return ["tar", "-C", BARN[name], *[f"--exclude={n}" for n in NOTES], "-cf", "-", *(what or ["."])]


def whole(target, part):
    return target+("/"+part["check"] if part.get("check") else "")


def fetch(host, path, target, label, part=None):
    """Copy a folder from the repository unless the platform already has all of it. An incomplete
    folder is replaced only once the full copy has arrived."""
    if exists(host, whole(target, part or {})):
        return
    step("复制 "+label)
    run(host, f"rm -rf {target}.partial && mkdir -p {target}.partial")
    send(pack(path), host, target+".partial")
    run(host, f"rm -rf {target}.old; if [ -e {target} ]; then mv {target} {target}.old; fi; "
              f"mv {target}.partial {target} && rm -rf {target}.old; sync")


def load_image(host, image, archive):
    if run(host, f"docker image inspect --format ok {image} 2>/dev/null || true").strip():
        return
    step("复制运行镜像 "+image.split("@")[0][:40])
    stream(["cat", str(BUNDLE/"images"/archive)], [*SSH, host, "docker load"])


def has_b70(host):
    return run(host, "grep -qs 0xe223 /sys/class/drm/renderD*/device/device && echo yes || true").strip() == "yes"


def present(host, root, items):
    """The ids of the items whose folders the target all has."""
    script = "".join(f"{' && '.join(['true']+[f'test -e '+whole(place(root, p['path']), p) for p in e['parts'] if p['kind'] == 'dir'])}"
                     f" && echo {e['id']} || true\n" for e in items)
    return run(host, script).split()


def install_models(host, root, config, name, card):
    """Copy what the model table gives this platform and it does not have yet. Nothing is removed."""
    kind = "b70" if card else "igpu"
    wanted = model_catalog.selected(model_catalog.load(config) if config else {}, name, kind)
    memory = int(run(host, "awk '/MemTotal/ {print int($2/1e6)}' /proc/meminfo").strip())
    for entry in [e for e in wanted if e["memory"] >= memory]:
        print(f"内存 {memory} GB 装不下 {entry['title']}，跳过", flush=True)
    wanted = [e for e in wanted if e["memory"] < memory]
    missing = []
    have = set(present(host, root, wanted))
    need = sum(e["size"] for e in wanted if e["id"] not in have and e["parts"])
    free = int(run(host, "df -BG --output=avail $HOME | tail -1 | tr -dc 0-9").strip())
    if need+5 > free:
        raise Failed(f"磁盘剩余 {free} GB，这次要复制约 {need:.0f} GB")
    run(host, f"mkdir -p {root}/private {root}/models/uhd {root}/models/llm {root}/models/vllm "
              f"{root}/models_extra {root}/models_genai; chmod 700 {root}/private")
    done = []
    for entry in wanted:
        if entry["id"] not in have:
            if not all(Path(BARN.get(p["path"], "/nonexistent")).is_dir() if p["kind"] == "dir"
                       else (BUNDLE/"images"/p["archive"]).is_file() for p in entry["parts"]):
                print("cifa 模型仓库里没有 "+entry["title"]+"，跳过", flush=True)
                missing.append(entry)
                continue
        for part in entry["parts"]:
            if part["kind"] == "dir":
                fetch(host, part["path"], place(root, part["path"]), f"{entry['title']} {entry['precision']}", part)
            else:
                load_image(host, part["ref"], part["archive"])
        done.append(entry["id"])
    required = [e["title"] for e in missing if e["required"]]
    if missing:
        print(f"模型仓库缺 {len(missing)} 项（必需 {len(required)}，可选 {len(missing)-len(required)}）", flush=True)
    if required:
        raise Failed("缺少必需模型 "+"、".join(required))
    return done


def answer_variant(installed):
    """The iGPU model that answers on a machine that has no 35B of its own on the iGPU."""
    for role in ("llm_9b_int4", "llm_9b_int8", "llm_qwen4"):
        if role in installed:
            return role
    return None


def check(host):
    out = run(host, f"""
echo HOME=$HOME
for d in /sys/class/drm/renderD*/device; do
  [[ $(cat $d/vendor) == 0x8086 && $(basename $(readlink -f $d)) == 0000:00:* ]] && echo IGPU=1 && break
done
grep -qs 0xe223 /sys/class/drm/renderD*/device/device && echo B70=1
echo IMAGE=$(docker image inspect --format '{{{{.Id}}}}' {OVMS} 2>/dev/null || true)
""")
    facts = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    if "IGPU" not in facts:
        raise Failed("没有找到 Intel 核显")
    return facts


def version():
    try:
        return (HERE/"VERSION").read_text("utf-8").split()[0]
    except (OSError, IndexError):
        return "dev"


def copy_code(host, root):
    """Unpack this code next to earlier releases; returns the new folder."""
    folder = f"{root}/releases/{version()}-{time.strftime('%m%d%H%M%S')}"
    run(host, f"mkdir -p {folder} {root}/app {root}/private; chmod 700 {root}/private")
    stream(["tar", "-C", str(HERE), "--exclude=__pycache__", "--exclude=p1.local.toml", "--exclude=hub_data",
            "-cf", "-", "."], [*SSH, host, f"tar -C {folder} -xf -"])
    run(host, "sync")  # a hard reboot right after a release would otherwise leave empty files
    return folder


def copy_models(host, root):
    """The basic models every platform gets."""
    base = f"{root}/models"
    have = run(host, f"mkdir -p {root}/app {root}/private {base}/uhd {root}/models_extra; chmod 700 {root}/private\n"
                     f"ls {base}; ls {root}/models_extra").split()
    for name in ("embedding", "query", "rerank", "whisper", "det", "rec", "inference.yml",
                 "synthetic.wav", "synthetic.png"):
        if name not in have:
            step("复制模型 "+name)
            send(pack("models", name), host, base)
    step("生成核显模型目录")
    # Weights are hard links; the few GPU graph files are unlinked and replaced by the repository's.
    run(host, f"cd {base}; for n in embedding query rerank whisper det rec; do [[ -e uhd/$n ]] || cp -al $n uhd/$n; done")
    stored = Path(BARN.get("models", ""))
    graphs = sorted(str(p.relative_to(stored)) for p in (stored/"uhd").rglob("*") if p.suffix in (".pbtxt", ".json"))
    stream(pack("models", *graphs), [*SSH, host, f"tar -C {base} --unlink-first -xf -"])
    run(host, "sync")


DATASETS = ("all", "base_txt", "multi_modal")  # the library sets of P1; the only thing taken from it


def copy_datasets(host, root):
    """P1's library sets for 03, each only when the target has no folder of that name.

    Never stops an update: when P1 cannot be reached or lacks a set, it says so and goes on."""
    if host == HAND_BUILT:
        return
    have = run(host, f"mkdir -p {root}/datasets; ls {root}/datasets").split()
    missing = [n for n in DATASETS if n not in have]
    if not missing:
        return
    incoming = f"{root}/datasets/.incoming"
    try:
        held = run(HAND_BUILT, f"cd {HAND_ROOT}/datasets 2>/dev/null && ls -d {' '.join(missing)} 2>/dev/null || true",
                   timeout=60).split()
        absent = [n for n in missing if n not in held]
        if absent:
            print("P1 没有数据集 "+" ".join(absent)+"，跳过", flush=True)
        missing = [n for n in missing if n in held]
        if not missing:
            return
        need = int(run(HAND_BUILT, f"du -sm {' '.join(f'{HAND_ROOT}/datasets/{n}' for n in missing)} | "
                                   "awk '{s+=$1} END {print s}'").strip() or 0)
        free = int(run(host, f"df -BM --output=avail {root} | tail -1 | tr -dc 0-9").strip())
        if need+5000 > free:
            print(f"磁盘剩余 {free} MB，数据集要 {need} MB，跳过", flush=True)
            return
        step("复制建库数据集 "+" ".join(missing))
        # unpacked aside and moved in whole, so a broken transfer leaves no half folder behind
        run(host, f"chmod -R u+w {incoming} 2>/dev/null; rm -rf {incoming}; mkdir -p {incoming}")
        stream([*SSH, HAND_BUILT, f"tar -C {HAND_ROOT}/datasets -cf - {' '.join(missing)}"],
               [*SSH, host, f"tar -C {incoming} -xf -"])
        # P1 keeps some sets read-only; moving a folder needs it writable, so lift that for the move only
        run(host, f"cd {incoming} && for n in {' '.join(missing)}; do [[ -e ../$n ]] && continue; "
                  f"m=$(stat -c %a $n) && chmod u+w $n && mv $n ../ && chmod $m ../$n; done; "
                  f"cd .. && chmod -R u+w {incoming} 2>/dev/null; rm -rf {incoming}; sync")
    except (Failed, subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"未能从 P1 复制数据集，跳过：{exc}", flush=True)
        try:
            run(host, f"chmod -R u+w {incoming} 2>/dev/null; rm -rf {incoming}", timeout=120)
        except (Failed, subprocess.SubprocessError, OSError):
            pass


def prepare_ovms(host, root, folder):
    """The OVMS variants are hard links to weights already copied, plus one graph per device."""
    step("准备 OVMS INT8 模型")
    run(host, f"cd {folder} && {root}/.venv/bin/python ovms_extra.py --weights {root}/models "
              f"--extra-root {root}/models_extra --ir-root {place(root, 'models_genai')}")


def local_llm(host, root, source):
    """True when the target serves the LLM itself; optionally set that up from an OpenVINO IR on it."""
    folder = f"{root}/models/uhd/llm"
    if source:
        step("配置本机大模型")
        # Hard links: the original folder stays untouched and no disk space is used.
        run(host, f"""
[[ -e {folder} ]] || cp -al {shlex.quote(source)} {folder}
gid=$(stat -c %g /dev/dri/renderD128)
[[ -f {folder}/graph.pbtxt ]] || docker run --rm --network none --user $(id -u):$(id -g) --device /dev/dri/renderD128 \\
  --group-add $gid -v {folder}:/model {OVMS} --configure --model_path /model --task text_generation \\
  --target_device GPU --pipeline_type VLM_CB --cache_size 6 --max_num_seqs 4 --enable_prefix_caching false
""")
    return run(host, f"test -f {folder}/graph.pbtxt && echo yes || true").strip() == "yes"


def site_script(root, name, hub_port, local=False, card=False, variant=None):
    none = not (local or card)  # no large model: nothing here can serve one
    third, dgpu = (("B70", "Arc Pro B70") if card else ("LLM", ""))
    return f"""
cd {root}/private
{root}/.venv/bin/python - <<'PY'
import json, re, openvino as ov
core = ov.Core()
def clean(text):
    return " ".join(re.sub(r"\\d+th Gen|\\((R|TM|iGPU|dGPU)\\)|GPU|Graphics|CPU", " ", text).split())
cpu = clean(core.get_property("CPU", "FULL_DEVICE_NAME"))
igpu = next(clean(core.get_property(d, "FULL_DEVICE_NAME")) for d in core.available_devices
            if d.startswith("GPU") and "INTEGRATED" in str(core.get_property(d, "DEVICE_TYPE")).upper())
igpu = igpu.replace("Intel ", "")
if igpu == "Intel":  # the driver reports no model name
    igpu = "核显"
try:  # a local answer model chosen for this machine survives a redeploy
    kept = json.load(open("site.json")).get("llm_variant")
except (OSError, ValueError):
    kept = None
kept = kept or {variant!r}
json.dump(dict(name={name!r}, cpu=cpu, cpu_short=cpu.replace("Intel Core ", ""), igpu=igpu, third={third!r},
               dgpu={dgpu!r} or igpu, llm_remote=False, llm_local={local}, llm_none={none}, llm_variant=kept if {none} else None, hub_port={hub_port}),
          open("site.json", "w"), ensure_ascii=False)
print(cpu, "/", igpu)
PY
"""


def serves_from_card(site):
    """True when the machine's own B70 serves the large model."""
    return not (site.get("llm_local") or site.get("llm_remote") or site.get("llm_none"))  # older files lack keys


def units(root, lan=False, card=False):
    """`lan` lets other machines on the network open the page; it is off unless asked for."""
    python = root+"/.venv/bin/python"
    web = (f"{python} web.py --mode external --config {root}/app/p1.local.toml --site {root}/private/site.json "
           f"--host {'0.0.0.0' if lan else '127.0.0.1'} --port 48860 --access-file {root}/private/access-token --weights {root}/models --uhd-port-offset 100 --max-concurrency 4 "
           f"--workspaces {root}/private/workspaces --samples {root}/private/host.jsonl "
           f"--extra-root {root}/models_extra --ir-root {root}/models_genai --operator-socket {root}/private/operator.sock "
           f"--broker-socket {root}/private/broker.sock")
    broker = f"{python} container_broker.py --socket {root}/private/broker.sock --weights {root}/models"+(" --allow-b70" if card else "")
    monitor = (f"/bin/sh -c 'exec {python} monitor.py --interval 200 --output {root}/private/host.jsonl "
               "--perf $(ls /usr/lib/linux-tools/$(uname -r)/perf /usr/bin/perf 2>/dev/null | head -1)'")
    return {"campus-unified-broker": broker, "campus-unified-monitor": monitor, "campus-unified": web}


def unit_file(command, workdir=None):
    return ("[Unit]\nAfter=network-online.target\n\n[Service]\n"
            + (f"WorkingDirectory={workdir}\n" if workdir else "")
            + f"ExecStart={command}\nRestart=always\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n")


def install(units_by_name, workdir=None):
    """Script that writes, enables and (re)starts user units."""
    script = "mkdir -p $HOME/.config/systemd/user\n"
    for name, command in units_by_name.items():
        script += (f"cat > $HOME/.config/systemd/user/{name}.service <<'UNIT'\n"
                   f"{unit_file(command, workdir)}UNIT\n")
    names = " ".join(units_by_name)
    return script + (f"export XDG_RUNTIME_DIR=/run/user/$(id -u)\nsystemctl --user daemon-reload\n"
                     f"systemctl --user enable -q {names}\nsystemctl --user restart {names}\n")


def tunnel(forward, host):
    return (f"/usr/bin/ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 "
            f"{forward} {shlex.quote(host)}")


START = """
python3 - <<'PY'
import json, os, time, urllib.request
base = "http://127.0.0.1:48860/"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
token = json.loads(op.open(urllib.request.Request(base+"session", b"{}", {"Content-Type": "application/json"}), timeout=60).read())["token"]
def rows():
    return json.loads(op.open(base+"services", timeout=60).read())["services"]
# Required: the large model when the site has one, and the basic services off the card. A card also
# holds the large model, so its other services may not fit; a service the workbench does not manage
# is not for this hardware. A service the broker cannot speak for stays in the list: what was
# required once is not dropped by a later look.
large = os.environ.get("CAMPUS_LARGE") == "1"
def chain(r):
    return "/OVMS/" in r["id"] or r["id"] == "B70/vLLM"
def unknown(r):
    return bool(r.get("unknown"))
needed, started = {"B70/vLLM"} if large else set(), set()
def look():
    final = [r for r in rows() if chain(r)]
    needed.update(r["id"] for r in final if not r["id"].startswith("B70/") and (r["managed"] or unknown(r)))
    for row in [r for r in final if r["managed"] and r["state"] == "stopped" and r["id"] not in started]:
        started.add(row["id"])
        body = json.dumps(dict(id=row["id"], action="start", confirm=True)).encode()
        headers = {"Content-Type": "application/json", "X-Workspace": token, "X-Campus-UI": "1"}
        try:
            op.open(urllib.request.Request(base+"service", body, headers), timeout=400).read()
            print("started", row["id"], flush=True)
        except OSError as exc:
            print("not started", row["id"], getattr(exc, "read", lambda: b"")().decode()[:200], flush=True)
    return final
look()
for attempt in range(30):
    time.sleep(60 if not attempt else 10)
    asked = len(started)
    final = look()
    seen = {r["id"]: r for r in final}
    # what was started just now is not in this snapshot yet: look again
    if final and len(started) == asked and not any(i not in seen or unknown(seen[i]) or seen[i]["state"] == "loading" for i in needed):
        break
every = rows()
final = [r for r in every if chain(r)]
seen = {r["id"]: r for r in final}
print("online", sum(r["state"] == "online" for r in every), "of", len(every))
for r in every:
    if r["state"] in ("fault", "loading"):
        print(r["id"], r["state"], r.get("error") or r.get("reason") or "")
def ready(ident):
    r = seen.get(ident)
    return bool(r) and r["state"] == "online" and not unknown(r)
failed = sorted(i for i in needed if not ready(i))
if not final:
    failed = ["服务清单为空"]
for i in failed:
    if i in needed and (i not in seen or unknown(seen[i])):
        print(i, "状态无法确认（代理不可用或清单缺项）")
others = [r for r in final if r["managed"] and r["id"] not in needed]
unfit = sum(not r["managed"] and not unknown(r) and r["id"] not in needed for r in final)
print(f"必需 {sum(map(ready, needed))}/{len(needed)} 就绪；可选 {sum(r['state'] == 'online' for r in others)}/{len(others)}；"
      f"本机硬件不适用 {unfit}")
if failed:
    print("REQUIRED-FAILED " + " ".join(failed))
PY
"""


def provision(host, ident, name, port, hub_port, llm_dir=None, own_card=False, password=None, models=None):
    prepare_host(host, password)
    step("检查目标机器")
    facts = check(host)
    root = f"{facts['HOME']}/{DEST}"
    if facts.get("IMAGE") != OVMS_ID:
        step("复制 OVMS 镜像")
        stream(["cat", str(BUNDLE/"images"/model_catalog.OVMS_TAR)], [*SSH, host, "docker load"])
    copy_models(host, root)
    step("复制代码")
    folder = copy_code(host, root)
    run(host, f"cat > {root}/app/p1.local.toml <<'TOML'\n{CONFIG}TOML\n")
    install_python(host, root)
    card = own_card or ("B70" in facts and not llm_dir)
    installed = install_models(host, root, models, name, card)
    copy_datasets(host, root)
    variant = None if card or llm_dir else answer_variant(installed)
    prepare_ovms(host, root, folder)
    local_model = local_llm(host, root, llm_dir)
    own_card = card
    step("识别硬件")
    print(run(host, site_script(root, name, hub_port, local_model, own_card, variant)).strip(), flush=True)
    step("启动工作台服务")
    run(host, f"loginctl enable-linger\nln -sfn {folder} {root}/running\n" + install(units(root, card=own_card), root+"/running"))
    step("建立访问隧道")
    # No platform borrows another machine's model; drop the tunnel an earlier deployment made.
    remote = f"campus-{ident}-llm"
    local = {f"campus-{ident}-web": tunnel(f"-L {BIND}:{port}:127.0.0.1:48860", host)}
    remove = (f"export XDG_RUNTIME_DIR=/run/user/$(id -u)\nif [[ -f $HOME/.config/systemd/user/{remote}.service ]]; then\n"
              f"systemctl --user disable -q --now {remote}; rm $HOME/.config/systemd/user/{remote}.service\nfi\n")
    subprocess.run(["bash", "-c", "set -e\n"+remove+install(local)], check=True, capture_output=True, timeout=60)
    step("启动模型容器")
    large = int(bool(card or local_model))
    output = run(host, f"sleep 5\nexport CAMPUS_LARGE={large}\n"+START, timeout=1800).strip()
    print(output, flush=True)
    for line in output.splitlines():
        if line.startswith("REQUIRED-FAILED "):
            raise Failed("必需服务未就绪 "+line.split(" ", 1)[1])
    step(f"完成: http://cifa.sh.intel.com:{port}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="user@ip with the hub's SSH key installed")
    parser.add_argument("--id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--hub-port", type=int, default=8850)
    parser.add_argument("--llm-dir", help="OpenVINO LLM IR already on the target; serve it there")
    parser.add_argument("--models", help="the hub's model table (JSON)")
    parser.add_argument("--own-card", action="store_true", help="serve the large model on the target's own B70(s)")
    args = parser.parse_args()
    password = os.environ.pop("CAMPUS_SUDO_PASSWORD", None)
    try:
        provision(args.host, args.id, args.name, args.port, args.hub_port, args.llm_dir, args.own_card, password, args.models)
    except (Failed, subprocess.SubprocessError, OSError) as exc:
        print("失败: "+str(exc), flush=True)
        sys.exit(1)
