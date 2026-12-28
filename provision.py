"""Deploy the workbench to another Intel machine. Runs on the hub host (cifa).

The hub reaches both the model source (P1) and the target with its own SSH key.
Models are streamed through the hub; the answer step uses P1's LLM over a tunnel.
Safe to run again: code is replaced, models already present are kept.
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "intel@10.239.89.51"
SOURCE_ROOT = "/home/intel/lingyun/e2e_demo_for_solution/campus_productivity"
SOURCE_IR = "/home/intel/lingyun/corecl/models_genai"
BIND = "10.112.106.87"  # where the hub host publishes platform pages
DEST = "campus_demo"    # under the target user's home
OVMS = "openvino/model_server:2026.5.0-gpu"
OVMS_ID = "sha256:9b750a5cc0cf23190830bdfb6b5ad07997b6cb69a42bf8d2e774cbaaa1d1588f"
LLM_PORT = 39127
PACKAGES = ("openvino==2026.5.1 openvino-genai==2026.5.1.0 openvino-tokenizers==2026.5.1.0 "
            "numpy faiss-cpu httpx opencv-python-headless pyyaml tokenizers==0.23.3")
NEEDED_GB = 9
CARD_NEEDED_GB = 75  # plus the vLLM image, the large model and the small vLLM models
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


def prerequisites(facts):
    """Everything missing that needs sudo, and the one command that supplies it; "" when ready."""
    user = facts.get("USER", "$USER")
    missing, packages, steps = [], [], []
    if "VENV" not in facts:
        missing.append("缺少 python3-venv")
        packages.append("python3-venv")
    if "DOCKER" not in facts:
        missing.append("用户不能使用 docker" if "HASDOCKER" in facts else "没有安装 docker")
        if "HASDOCKER" not in facts:
            packages.append("docker.io")
        # a running user manager keeps the old groups until it restarts
        steps += [f"sudo usermod -aG docker {user}", f"sudo loginctl enable-linger {user}",
                  f"sudo systemctl restart user@$(id -u {user})"]
    if not missing:
        return ""
    if packages:
        steps.insert(0, "sudo apt-get update && sudo apt-get install -y "+" ".join(packages))
    return "；".join(missing)+"。在目标机器上执行后重新部署:\n"+" && ".join(steps)


def check(host):
    out = run(host, f"""
echo HOME=$HOME
python3 -c 'import venv, ensurepip' && echo VENV=1
docker ps >/dev/null && echo DOCKER=1
command -v docker >/dev/null && echo HASDOCKER=1
echo USER=$(id -un)
for d in /sys/class/drm/renderD*/device; do
  [[ $(cat $d/vendor) == 0x8086 && $(basename $(readlink -f $d)) == 0000:00:* ]] && echo IGPU=1 && break
done
grep -qs 0xe223 /sys/class/drm/renderD*/device/device && echo B70=1
echo FREE=$(df -BG --output=avail $HOME | tail -1 | tr -dc 0-9)
test -d $HOME/{DEST}/models_extra/qwen3vl_reranker && echo HAVE=1
echo IMAGE=$(docker image inspect --format '{{{{.Id}}}}' {OVMS} 2>/dev/null || true)
""")
    facts = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    lacking = prerequisites(facts)
    if lacking:
        raise Failed(lacking)
    if "IGPU" not in facts:
        raise Failed("没有找到 Intel 核显")
    needed = CARD_NEEDED_GB if "B70" in facts else NEEDED_GB
    if "HAVE" not in facts and int(facts.get("FREE") or 0) < needed:
        raise Failed(f"磁盘剩余 {facts.get('FREE')} GB，至少需要 {needed} GB")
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
    base = f"{root}/models"
    have = run(host, f"mkdir -p {root}/app {root}/private {base}/uhd {root}/models_extra; chmod 700 {root}/private\n"
                     f"ls {base}; ls {root}/models_extra").split()
    for name in ("embedding", "query", "rerank", "whisper", "det", "rec", "inference.yml",
                 "synthetic.wav", "synthetic.png"):
        if name not in have:
            step("复制模型 "+name)
            stream([*SSH, SOURCE, f"tar -C {SOURCE_ROOT}/models -cf - {name}"],
                   [*SSH, host, f"tar -C {base} -xf -"])
    for name in ("ppocrv5_server", "siglip2", "qwen3vl_embedding", "qwen3vl_reranker",
                 "ppocrv5_mobile_int8", "ppocrv5_server_int8", "siglip2_int8", "whisper_int8"):
        if name not in have:
            step("复制模型 "+name)
            stream([*SSH, SOURCE, f"tar -C {SOURCE_ROOT}/models_extra -cf - {name}"],
                   [*SSH, host, f"tar -C {root}/models_extra -xf -"])
    if "ready" not in run(host, f"test -f {root}/models_genai/bge-reranker-base/int8/openvino_model.bin && echo ready || true"):
        step("复制模型 bge-reranker-base INT8")
        run(host, f"mkdir -p {root}/models_genai")
        stream([*SSH, SOURCE, f"tar -C {SOURCE_IR} -cf - bge-reranker-base/int8"],
               [*SSH, host, f"tar -C {root}/models_genai -xf -"])
    step("生成核显模型目录")
    # Weights are hard links; the few GPU graph files are unlinked and replaced by P1's.
    run(host, f"cd {base}; for n in embedding query rerank whisper det rec; do [[ -e uhd/$n ]] || cp -al $n uhd/$n; done")
    stream([*SSH, SOURCE, f"cd {SOURCE_ROOT}/models && find uhd -name graph.pbtxt -o -name '*.json' | tar -cf - -T -"],
           [*SSH, host, f"tar -C {base} --unlink-first -xf -"])
    run(host, "sync")


def prepare_ovms(host, root, folder):
    """The OVMS variants are hard links to weights already copied, plus one graph per device."""
    step("准备 OVMS INT8 模型")
    run(host, f"cd {folder} && {root}/.venv/bin/python ovms_extra.py --weights {root}/models "
              f"--extra-root {root}/models_extra --ir-root {root}/models_genai")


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


def card_llm(host, root):
    """Give a machine with its own B70 the source's vLLM image and large-model weights."""
    from container_broker import LLM, VLLM, VLLM_ID
    if VLLM_ID not in run(host, f"docker image inspect --format '{{{{.Id}}}}' {VLLM_ID} 2>/dev/null || true"):
        step("从 P1 复制 vLLM 镜像")
        stream([*SSH, SOURCE, f"docker save {VLLM.split('@')[0]}"], [*SSH, host, "docker load"])
    if "ready" not in run(host, f"test -f {root}/models/{LLM}/model.safetensors.index.json && echo ready || true"):
        step("复制大模型权重")
        run(host, f"mkdir -p {root}/models")
        stream([*SSH, SOURCE, f"tar -C {SOURCE_ROOT}/models -cf - {LLM}"], [*SSH, host, f"tar -C {root}/models -xf -"])
    # The small models the card can also serve with vLLM; without the weights they cannot start.
    have = run(host, f"ls {root}/models/vllm 2>/dev/null || true").split()
    for name in run(SOURCE, f"ls {SOURCE_ROOT}/models/vllm").split():
        if name not in have:
            step("复制 B70 模型 "+name)
            run(host, f"mkdir -p {root}/models/vllm")
            stream([*SSH, SOURCE, f"tar -C {SOURCE_ROOT}/models/vllm -cf - {name}"],
                   [*SSH, host, f"tar -C {root}/models/vllm -xf -"])
    run(host, "sync")


def site_script(root, name, hub_port, local=False, card=False):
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
           f"--extra-root {root}/models_extra --operator-socket {root}/private/operator.sock "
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
import json, time, urllib.request
base = "http://127.0.0.1:48860/"
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
token = json.loads(op.open(urllib.request.Request(base+"session", b"{}", {"Content-Type": "application/json"}), timeout=60).read())["token"]
def rows():
    return json.loads(op.open(base+"services", timeout=60).read())["services"]
for row in [r for r in rows() if ("/OVMS/" in r["id"] or r["id"] == "B70/vLLM") and r["managed"] and r["state"] == "stopped"]:
    body = json.dumps(dict(id=row["id"], action="start", confirm=True)).encode()
    headers = {"Content-Type": "application/json", "X-Workspace": token, "X-Campus-UI": "1"}
    try:
        op.open(urllib.request.Request(base+"service", body, headers), timeout=400).read()
        print("started", row["id"], flush=True)
    except OSError as exc:
        print("not started", row["id"], getattr(exc, "read", lambda: b"")().decode()[:200], flush=True)
time.sleep(60)
final = rows()
print("online", sum(r["state"] == "online" for r in final), "of", len(final))
for r in final:
    if r["state"] in ("fault", "loading"):
        print(r["id"], r["state"], r.get("error") or r.get("reason") or "")
PY
"""


def provision(host, ident, name, port, hub_port, llm_dir=None, own_card=False):
    step("检查目标机器")
    facts = check(host)
    root = f"{facts['HOME']}/{DEST}"
    if facts.get("IMAGE") != OVMS_ID:
        step("从 P1 复制 OVMS 镜像")
        stream([*SSH, SOURCE, f"docker save {OVMS}"], [*SSH, host, "docker load"])
    copy_models(host, root)
    step("复制代码")
    folder = copy_code(host, root)
    run(host, f"cat > {root}/app/p1.local.toml <<'TOML'\n{CONFIG}TOML\n")
    step("安装 Python 依赖")
    run(host, f"""
set -a; . /etc/environment; set +a
[[ -x {root}/.venv/bin/python ]] || python3 -m venv {root}/.venv
{root}/.venv/bin/pip install -q --no-cache-dir --timeout 90 {PACKAGES}
""", timeout=1800)
    prepare_ovms(host, root, folder)
    local_model = local_llm(host, root, llm_dir)
    own_card = own_card or ("B70" in facts and not local_model)
    if own_card:
        card_llm(host, root)
    step("识别硬件")
    print(run(host, site_script(root, name, hub_port, local_model, own_card)).strip(), flush=True)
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
    print(run(host, "sleep 5\n"+START, timeout=1800).strip(), flush=True)
    step(f"完成: http://cifa.sh.intel.com:{port}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="user@ip with the hub's SSH key installed")
    parser.add_argument("--id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--hub-port", type=int, default=8850)
    parser.add_argument("--llm-dir", help="OpenVINO LLM IR on the target; serve it there instead of using P1")
    parser.add_argument("--own-card", action="store_true", help="serve the large model on the target's own B70(s)")
    args = parser.parse_args()
    try:
        provision(args.host, args.id, args.name, args.port, args.hub_port, args.llm_dir, args.own_card)
    except (Failed, subprocess.SubprocessError, OSError) as exc:
        print("失败: "+str(exc), flush=True)
        sys.exit(1)
