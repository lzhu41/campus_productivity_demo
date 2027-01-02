"""P1 operator process. Start and stop this project's own model containers.

A container is controlled only when its name, image, command, port, model mount and
device all match this project's definition, so containers started by deploy.sh are
recognized, a restarted broker loses nothing and foreign containers are never touched.
"""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time

import affinity
import bline
import igpu_llm as llms
import monitor
from operator_access import drop_stale
import ovms_extra
import vllm_pooling
from deployment_config import defaults, validate_settings


OVMS_IMAGE = "openvino/model_server:2026.5.0-gpu"
OVMS_ID = "sha256:9b750a5cc0cf23190830bdfb6b5ad07997b6cb69a42bf8d2e774cbaaa1d1588f"
VLLM_ID = "sha256:93ce21e9347e3087b2292dda4b3e3a64aa9b40a1d2155f658d7c4263ea376e6f"
VLLM = "vllm/vllm-openai-xpu:v0.35.0@" + VLLM_ID
LLM = "Qwen3.6-35B-A3B-AWQ"
LABEL = "campus.p1.settings"
# Seconds a running container may stay not ready before it is reported as a fault.
LOAD_LIMIT = dict(B70=900, CPU=240, UHD770=240, NPU=240)
NPU_NODE = Path("/dev/accel/accel0")
ROLES = {
    "doc": ("embedding", "bge-large-zh-v1.5"),
    "rerank": ("rerank", "bge-reranker-large"),
    "asr": ("whisper", "whisper-large-v3-turbo"),
    "det": ("det", "ppocrv5_det"),
    "rec": ("rec", "ppocrv5_rec"),
}
PORTS = dict(doc=39121, rerank=39123, asr=39124, det=39125, rec=39126)


@dataclass(frozen=True)
class Unit:
    device: str
    role: str
    port: int
    folder: str
    model: str
    name: str


def units(prefix="case1", offset=0, igpu_llm=False, weights=None):
    """The deploy.sh layout. A different prefix and port offset isolate test containers."""
    result = {}
    for device, extra in (("CPU", 0), ("UHD770", 100)):
        for role, (folder, model) in ROLES.items():
            port = PORTS[role] + extra + offset
            result[f"{device}/{role}"] = Unit(device, role, port, folder, model,
                                             f"{prefix}-{role}-{port}")
    port = 39127 + offset
    if not igpu_llm:  # Small models may share the B70, on their own port block.
        for role, (folder, model) in ROLES.items():
            small = PORTS[role] + 200 + offset
            result[f"B70/{role}"] = Unit("B70", role, small, folder, model, f"{prefix}-{role}-{small}")
    if not igpu_llm:
        for name, (folder, small, _) in vllm_pooling.MODELS.items():
            result[f"B70/{name}"] = Unit("B70", name, small+offset, folder, folder,
                                         f"{prefix}-{name.replace('_', '-')}-{small+offset}")
    for role, item in llms.VARIANTS.items():
        if weights and llms.present(weights, role):
            own = item.port+offset
            result[f"UHD770/{role}"] = Unit("UHD770", role, own, item.folder, item.served,
                                            f"{prefix}-{role.replace('_', '-')}-{own}")
    for name, item in ovms_extra.VARIANTS.items():
        if weights and ovms_extra.present(weights, name):
            for device in item.devices:
                if device == "B70" and igpu_llm or device == "NPU" and not NPU_NODE.exists():
                    continue
                own = ovms_extra.port(name, device, offset)
                result[f"{device}/{name}"] = Unit(device, name, own, name, item.model,
                                                 f"{prefix}-{name.replace('_', '-')}-{own}")
    if igpu_llm:  # A machine without the B70 serves the LLM with OVMS from models/uhd/llm.
        result["UHD770/llm"] = Unit("UHD770", "llm", port, "llm", LLM, f"{prefix}-llm-{port}")
    else:
        result["B70/llm"] = Unit("B70", "llm", port, LLM, LLM, f"{prefix}-b70-35-{port}")
        if weights and bline.present(weights):
            own = bline.PORT+offset
            result[bline.BROKER] = Unit("B70", bline.ROLE, own, bline.FOLDER, bline.MODEL, f"{prefix}-bline-{own}")
    return result


UNITS = units()


def is_vllm(unit):
    return unit.device == "B70" and unit.role == "llm"


def kind(unit):
    """Which settings a unit takes: vLLM arguments, CPU binding, the card of a small model on
    a B70, or none for the iGPU."""
    if is_bline(unit):
        return "BLINE"
    if is_vllm(unit):
        return "B70"
    return "CPU" if unit.device == "CPU" else "CARD" if unit.device == "B70" else "UHD770"


def is_extra_llm(unit):
    return unit.role in llms.VARIANTS


def image_of(unit):
    """(what `docker create` is given, the id a container of this unit must have)."""
    if is_extra_llm(unit):
        image = llms.VARIANTS[unit.role].image
        return image, image
    return OVMS_IMAGE, OVMS_ID


def is_bline(unit):
    return unit.role == bline.ROLE


class Refused(Exception):
    """Only constant, operator-safe messages."""


LOCAL_ERRORS = (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError,
                AttributeError, RecursionError)
OPERATION_ERRORS = (Refused, *LOCAL_ERRORS)


def require(condition, message):
    if not condition:
        raise Refused(message)


def docker(*args, timeout=15):
    # Explicit local daemon, no inherited Docker context, proxy config or shell.
    result = subprocess.run(
        ["/usr/bin/docker", "--host=unix:///var/run/docker.sock", *args],
        env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LC_ALL": "C"},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        if args[:2] == ("container", "inspect") and re.fullmatch(
                r"Error(?: response from daemon)?: No such (?:object|container): "
                + re.escape(args[-1]), result.stderr.strip()):
            return None
        raise Refused("Local Docker operation failed")
    return result.stdout.strip()


def inspect(name):
    raw = docker("container", "inspect", name)
    if raw is None:
        return None
    info, = json.loads(raw)
    require(info["Name"] == "/"+name, "Container name mismatch")
    return info


def inspect_all(names):
    """{name: info} of those that exist, with two docker processes however many names there are."""
    present = set((docker("ps", "-a", "--format", "{{.Names}}") or "").split())
    wanted = [name for name in names if name in present]
    if not wanted:
        return {}
    infos = json.loads(docker("container", "inspect", *wanted))
    found = {info["Name"].removeprefix("/"): info for info in infos}
    require(set(found) == set(wanted), "Container name mismatch")
    return found


def vacant(port):
    with socket.socket() as sock:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
        except OSError:
            raise Refused("Loopback port unavailable") from None


def parallel(settings):
    """How many cards a vLLM launch takes: each data-parallel replica spans TP cards."""
    return settings["tensor_parallel_size"]*settings["data_parallel_size"]


def renders(device):
    # "UHD770" is the service key of the integrated GPU, which always sits on PCI bus 00.
    matches = []
    for drm in Path("/sys/class/drm").glob("renderD[0-9]*"):
        pci = (drm/"device").resolve(strict=True)
        if (pci/"vendor").read_text().strip() != "0x8086":
            continue
        if (not pci.name.startswith("0000:00:") if device == "UHD770"
                else (pci/"device").read_text().strip() != "0xe223"):
            continue
        node = Path("/dev/dri")/drm.name
        st = node.lstat()
        require(stat.S_ISCHR(st.st_mode) and (drm/"dev").read_text().strip()
                == f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"
                and re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", pci.name),
                "Unverified DRM device")
        matches.append((node, st.st_gid, pci))
    require(matches and (device == "B70" or len(matches) == 1), "Missing or ambiguous Intel device")
    return sorted(matches, key=lambda m: m[2].name)


def render(device):
    """The first card in PCI order; only the large model ever spans more than one."""
    return renders(device)[0]


def nodes(unit, settings):
    """(node, gid) of every GPU a container maps."""
    if unit.device == "CPU":
        return []
    if unit.device == "NPU":
        st = NPU_NODE.lstat()
        require(stat.S_ISCHR(st.st_mode), "Unverified NPU device")
        return [(NPU_NODE, st.st_gid)]
    if is_bline(unit):  # one or two cards, as many as the machine has
        return [card[:2] for card in renders("B70")[:2]]
    need = parallel(settings) if is_vllm(unit) else 1
    if need == 1:
        if unit.device == "B70" and not is_vllm(unit):
            cards = renders("B70")
            require(settings.get("card", 0) < len(cards), "No such B70 card")
            return [cards[settings.get("card", 0)][:2]]
        return [render(unit.device)[:2]]
    cards = renders("B70")
    require(need <= len(cards), "TP x DP exceeds the number of B70 cards")
    return [card[:2] for card in cards[:need]]


def is_pooling(unit):
    return unit.role in vllm_pooling.KINDS


def is_classic(unit):
    """A plain IR model behind the KServe API, not a MediaPipe graph."""
    if unit.role in ovms_extra.VARIANTS:
        return not ovms_extra.VARIANTS[unit.role].graph
    return unit.role in ("det", "rec")


def is_multimodal(unit):
    return unit.role in ovms_extra.VARIANTS and bool(ovms_extra.VARIANTS[unit.role].graphs)


def base_dir(root, unit):
    """CPU graphs and the LLM weights sit in the root; GPU graphs of small models in uhd."""
    if is_extra_llm(unit):
        return llms.folder(root, unit.role)
    if unit.role in ovms_extra.VARIANTS:
        return ovms_extra.folder(root, unit.role, unit.device)
    if is_pooling(unit):
        return root/"vllm"/unit.folder
    return (root if unit.device == "CPU" or is_vllm(unit) or is_bline(unit) else root/"uhd")/unit.folder


def model_dir(root, unit):
    folder = base_dir(root, unit)
    require(folder.resolve(strict=True) == folder and folder.is_dir()
            and not any(c in str(folder) for c in ',\"\r\n'), "Invalid model directory")
    files = list(folder.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in files),
            "Unsafe model tree")
    if is_extra_llm(unit):
        require((folder/"graph.pbtxt").is_file() and any(folder.glob("*.bin")), "Missing model weights")
    elif is_pooling(unit):
        require(vllm_pooling.present(root, unit.role), "Missing model weights")
    elif is_bline(unit):
        require(any(folder.glob("*.safetensors")), "Missing model weights")
    elif is_vllm(unit):
        config = json.loads((folder/"config.json").read_text())
        q = config["quantization_config"]
        require(config["model_type"] == "qwen3_5_moe"
                and config.get("text_config", config)["num_experts"] == 256
                and q["quant_method"] == "compressed-tensors"
                and any(g["weights"]["num_bits"] == 4 and g["weights"]["group_size"] == 32
                        for g in q["config_groups"].values())
                and any(folder.glob("*.safetensors")), "Unexpected B70 model")
    elif is_multimodal(unit):
        lost = ovms_extra.missing(root, unit.role, unit.device)
        require(not lost, ovms_extra.lacking(lost))
    elif is_classic(unit):
        require(all((folder/"1"/f).is_file() for f in ("model.xml", "model.bin")),
                "Missing OCR IR")
    else:
        graph = (folder/"graph.pbtxt").read_text()
        target = "CPU" if unit.device == "CPU" else "GPU"
        targets = re.findall(r'\b(?:target_device|device)\s*:\s*"([^"]+)"',
                             re.sub(r"#.*", "", graph))
        subconfig = folder/"subconfig.json"
        if subconfig.is_file():
            for entry in json.loads(subconfig.read_text())["model_config_list"]:
                targets.append(entry["config"].get("target_device", "CPU"))
        require(target in targets and set(targets) <= {target, "CPU"}
                and any(p.suffix == ".xml" and p.with_suffix(".bin").is_file() for p in files),
                "Missing IR or unexpected graph target")
    return folder


def cpulist(text):
    result = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        start, end = int(first), int(last or first)
        require(0 <= start <= end < 65536, "Invalid CPU range")
        result.update(range(start, end+1))
    return sorted(result)


def command(unit, settings):
    """Container arguments after the image, identical to deploy.sh."""
    if is_bline(unit):
        return bline.COMMAND
    if unit.role == "vllm_ocrvl":  # as PaddleOCR serves it with vLLM
        return ["/model", "--served-model-name", unit.model, "--dtype", "float16", "--max-model-len", "8192",
                "--max-num-batched-tokens", "16384", "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0",
                "--trust-request-mm-kwargs", "--gpu-memory-utilization", str(vllm_pooling.MODELS[unit.role][2])]
    if unit.role in vllm_pooling.VL:  # text and pictures; bfloat16 as the models are published
        args = ["/model", "--served-model-name", unit.model, "--runner", "pooling", "--dtype", "bfloat16",
                "--trust-remote-code", "--max-model-len", "8192", "--kv-cache-memory-bytes", "2g",
                "--gpu-memory-utilization", str(vllm_pooling.MODELS[unit.role][2])]
        if unit.role == vllm_pooling.VL_EMBED:
            return args + ["--convert", "embed"]
        return args + ["--convert", "classify", "--hf-overrides",
                       '{"architectures":["Qwen3VLForSequenceClassification"],'
                       '"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}',
                       "--chat-template", vllm_pooling.TEMPLATE.read_text("utf-8")]
    if is_pooling(unit):
        return ["/model", "--served-model-name", unit.model, "--runner", "pooling", "--dtype", "float16",
                "--enforce-eager", "--max-model-len", "512",
                "--gpu-memory-utilization", str(vllm_pooling.MODELS[unit.role][2])]
    if is_vllm(unit):
        args = ["/model", "--served-model-name", LLM]
        for key in ("max_model_len", "max_num_seqs"):
            args += ["--"+key.replace("_", "-"), str(settings[key])]
        for key in ("tensor_parallel_size", "data_parallel_size"):
            if settings[key] > 1:  # Omitted at 1, so containers started before these stay recognized.
                args += ["--"+key.replace("_", "-"), str(settings[key])]
        return args + ["--language-model-only", "--enforce-eager",
                       "--gpu-memory-utilization", str(settings["gpu_memory_utilization"])]
    if is_multimodal(unit):
        return ["--config_path", "/model/config.json", "--rest_port", "8000", "--rest_workers", "4"]
    args = ["--model_path", "/model", "--model_name", unit.model]
    if is_classic(unit):
        args += ["--target_device", "CPU" if unit.device == "CPU" else "GPU"]
    if unit.role in ovms_extra.VARIANTS and ovms_extra.VARIANTS[unit.role].precision == "FP32":
        # the official pipeline computes in FP32; a GPU's FP16 default changes what UVDoc returns
        args += ["--plugin_config", '{"INFERENCE_PRECISION_HINT":"f32"}']
    return args + ["--rest_port", "8000", "--rest_workers", "4"]


def launch_settings(unit, info):
    """Read the effective settings back from a running container."""
    if is_vllm(unit):
        cmd = info["Config"]["Cmd"]
        value = lambda flag: cmd[cmd.index(flag)+1]
        return validate_settings("B70", dict(
            gpu_memory_utilization=float(value("--gpu-memory-utilization")),
            max_model_len=int(value("--max-model-len")), max_num_seqs=int(value("--max-num-seqs")),
            mtp=False, num_speculative_tokens=0,
            **{k: int(value("--"+k.replace("_", "-"))) if "--"+k.replace("_", "-") in cmd else 1
               for k in ("tensor_parallel_size", "data_parallel_size")}))
    if is_bline(unit):  # containers made before the settings existed carry an empty label
        saved = json.loads((info["Config"].get("Labels") or {}).get(LABEL) or "{}")
        return validate_settings("BLINE", saved or defaults("BLINE"))
    if unit.device == "B70":  # the card it maps; containers made before the setting carry none
        mapped = [d["PathOnHost"] for d in info["HostConfig"].get("Devices") or []]
        cards = [str(card[0]) for card in renders("B70")]
        return {"card": cards.index(mapped[0]) if len(mapped) == 1 and mapped[0] in cards else 0}
    if unit.device != "CPU":
        return {}
    saved = (info["Config"].get("Labels") or {}).get(LABEL)
    return validate_settings("CPU", json.loads(saved)) if saved else {"mode": "auto"}


# Docker states of a container with no process left.
EXITED = ("exited", "dead", "created")


def verify(info, cpus):
    state = info["State"]
    require(state["Status"] == "running" and state["Pid"] > 0, "Container not running")
    if cpus:
        status = Path(f"/proc/{int(state['Pid'])}/status").read_text()
        allowed = re.search(r"^Cpus_allowed_list:\s*(\S+)", status, re.M)
        require(allowed and cpulist(allowed[1]) == cpus and affinity.verify(state["Pid"], cpus),
                "CPU binding mismatch")


def ready(unit, headers=None):
    llm = is_vllm(unit) or is_pooling(unit) or is_bline(unit)
    ocr = is_classic(unit)
    paths = ["/v2/models/"+unit.model if ocr else ("/v1/models" if llm else "/v3/models")]
    names = [unit.model]
    if is_multimodal(unit):  # every graph must answer, not only the one named like the model
        names = [ovms_extra.graph_name(unit.role, g) for g in ovms_extra.VARIANTS[unit.role].graphs]
        paths = ["/v2/models/"+name for name in names]
    try:
        found = []
        for endpoint in ("/health" if llm else "/v2/health/ready", *paths):
            conn = http.client.HTTPConnection("127.0.0.1", unit.port, timeout=.6)
            try:
                conn.request("GET", endpoint, headers=headers or {})
                response = conn.getresponse()
                if response.status != 200:
                    return False
                data = response.read(65537)
                if len(data) > 65536:
                    return False
                found.append(data)
            finally:
                conn.close()
        if ocr:
            return [json.loads(data)["name"] for data in found[1:]] == names
        return any(r["id"] == unit.model for r in json.loads(found[-1])["data"])
    except TimeoutError:
        return None  # it took the connection and did not answer in time: a server at full load does
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError):
        return False


def age(info):
    stamp = info["State"]["StartedAt"][:19]
    started = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc)-started).total_seconds()


def gpu_free(node, own, shared=(), message="GPU in use by another container"):
    """Refuse to start while another running container already maps this GPU."""
    ids = (docker("ps", "-q", "--no-trunc") or "").split()
    for cid in ids:
        raw = docker("container", "inspect", "--format",
                     "{{.Name}} {{json .HostConfig.Devices}}", cid)
        if raw is None:
            continue
        name, devices = raw.split(" ", 1)
        if name == "/"+own or name[1:] in shared:
            continue
        require(not any(d["PathOnHost"] == str(node) for d in json.loads(devices) or []),
                message)


class Broker:
    def __init__(self, weights, allow_b70=False, prefix="case1", offset=0):
        self.root = weights.resolve(strict=True)
        self.allow_b70 = allow_b70
        self.units = units(prefix, offset, (self.root/"uhd"/"llm"/"graph.pbtxt").is_file(), self.root)
        self.mutation = threading.Lock()
        self.locks = {unit: threading.Lock() for unit in self.units.values()}
        self.start_ms = {}
        self.answered = {}  # container that last passed the probe, per unit
        self.changed = {}  # when the broker last started or stopped each unit
        self.listing = threading.Lock()
        self.flight = None  # (result, time taken) of the listing under way

    def folder(self, unit):
        return base_dir(self.root, unit)

    def bline_matches(self, unit, info):
        host = info["HostConfig"]
        mounts = {m["Destination"]: (m["Source"], m["RW"]) for m in info["Mounts"]}
        return (info["Image"] == bline.IMAGE_ID and info["Config"]["Cmd"] == bline.COMMAND
                and host["PortBindings"] == {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(unit.port)}]}
                and mounts == {bline.MOUNT: (str(self.folder(unit)), False),
                               bline.KEY_MOUNT: (str(bline.key_file(self.root)), False)}
                and [d["PathOnHost"] for d in host.get("Devices") or []]
                == [str(node) for node, _ in nodes(unit, {})])

    def matches(self, unit, info):
        try:
            if is_bline(unit):
                return self.bline_matches(unit, info)
            host = info["HostConfig"]
            mounts = [m for m in info["Mounts"] if m["Destination"] == "/model"]
            return (info["Image"] == (VLLM_ID if is_vllm(unit) or is_pooling(unit) else image_of(unit)[1])
                    and info["Config"]["Cmd"] == command(unit, launch_settings(unit, info))
                    and host["PortBindings"] == {"8000/tcp": [{"HostIp": "127.0.0.1",
                                                              "HostPort": str(unit.port)}]}
                    and len(mounts) == 1 and mounts[0]["Source"] == str(self.folder(unit))
                    and mounts[0]["RW"] is False
                    and [d["PathOnHost"] for d in host.get("Devices") or []]
                    == [str(node) for node, _ in nodes(unit, launch_settings(unit, info))])
        except (Refused, *LOCAL_ERRORS):
            return False

    def one_large_model(self, unit):
        """The machine's own iGPU model and one too large to share memory with it: one at a time."""
        alone = [u for u in self.units.values() if is_extra_llm(u) and llms.VARIANTS[u.role].alone]
        own = [u for u in self.units.values() if u.device == "UHD770" and u.role == "llm"]
        for other in own if unit in alone else alone if unit in own else []:
            info = inspect(other.name)
            require(not info or info["State"]["Status"] != "running", llms.TAKEN)

    def startable(self, unit, settings=None):
        self.one_large_model(unit)
        if unit.device == "B70":
            require(self.allow_b70, "B70 disabled by operator")
            # Foreign users of a card block the large models; our own do not: the free video
            # memory decides what fits next to what (web.py).
            if is_vllm(unit) or is_bline(unit):
                ours = {u.name for u in self.units.values() if u.device == "B70"}
                for node, _ in nodes(unit, settings or defaults(kind(unit))):
                    gpu_free(node, unit.name, ours)
        model_dir(self.root, unit)

    def prepare(self, unit, settings):
        folder = model_dir(self.root, unit)
        args = ["create", "--pull=never", "--name", unit.name,
                "--label", LABEL+"="+json.dumps(settings, separators=(",", ":")),
                "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "-p", f"127.0.0.1:{unit.port}:8000",
                "--mount", f"type=bind,src={folder},dst={bline.MOUNT if is_bline(unit) else '/model'},readonly"]
        if is_bline(unit):
            mapped = nodes(unit, settings)
            for node, _ in mapped:
                args += ["--device", str(node)]
            for gid in sorted({gid for _, gid in mapped}):
                args += ["--group-add", str(gid)]
            key = bline.ensure_key(self.root)
            args += ["--ulimit", "memlock=-1", "--mount", f"type=bind,src={key},dst={bline.KEY_MOUNT},readonly",
                     *bline.container_args(len(mapped), settings or None), bline.IMAGE_ID]
            return args + command(unit, settings)
        if unit.device == "CPU":
            if settings != {"mode": "auto"}:
                cpus = sorted(affinity.resolve(settings))
                require(cpus and all(type(n) is int and n >= 0 for n in cpus), "Invalid affinity")
                args += ["--cpuset-cpus", ",".join(map(str, cpus))]
        else:
            mapped = nodes(unit, settings)
            for node, _ in mapped:
                args += ["--device", str(node)]
            for gid in sorted({gid for _, gid in mapped}):
                args += ["--group-add", str(gid)]
            if len(mapped) > 1:
                # oneCCL hands buffers between the card processes with pidfd_getfd, which Docker's
                # seccomp profile only permits with this capability; the process stays unprivileged.
                args += ["--cap-add=SYS_PTRACE", "-e", "CCL_ZE_IPC_EXCHANGE=pidfd"]
        if unit.role in vllm_pooling.VL:  # oneCCL looks the card up by its PCI path
            args += ["--mount", "type=bind,src=/dev/dri/by-path,dst=/dev/dri/by-path,readonly"]
        if is_vllm(unit) or is_pooling(unit):
            args += ["--shm-size", "2g", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
                     "-e", "VLLM_NO_USAGE_STATS=1", VLLM]
        else:
            args.append(image_of(unit)[0])
        return args + command(unit, settings)

    def leftover(self, info):
        """A stopped container of this project: it counts as none, and a start replaces it. What it
        was made with is not compared: a reboot numbers devices anew and settings move on."""
        return info["State"]["Status"] in EXITED and LABEL in (info["Config"].get("Labels") or {})

    def current(self, unit):
        info = inspect(unit.name)
        require(info is None or self.leftover(info)
                or info["State"]["Status"] not in EXITED and self.matches(unit, info),
                "Container differs from project definition")
        return info

    def remove(self, unit):
        info = self.current(unit)
        require(info, "No container")
        cid = info["Id"]
        if info["State"]["Status"] == "running":
            docker("stop", "-t", "30", cid, timeout=60)
        # deploy.sh containers use --rm and may already be disappearing.
        try:
            docker("rm", "-f", cid)
        except Refused:
            pass
        for _ in range(40):
            if inspect(unit.name) is None:
                break
            time.sleep(.5)
        require(inspect(unit.name) is None, "Removal not verified")
        self.start_ms.pop(unit, None)

    def launch(self, unit, settings):
        args = self.prepare(unit, settings)
        vacant(unit.port)
        cid = docker(*args)
        require(re.fullmatch("[a-f0-9]{64}", cid), "Invalid container identity")
        try:
            docker("start", cid, timeout=60)
        except OPERATION_ERRORS:
            docker("rm", "-f", cid)
            raise

    def change(self, unit, action, settings):
        if action == "stop":
            self.remove(unit)
            return
        info = self.current(unit)
        running = bool(info) and info["State"]["Status"] == "running"
        require(action == "apply" or not running, "Already started")
        self.startable(unit, settings)
        previous = launch_settings(unit, info) if running else None
        if info:
            self.remove(unit)
        try:
            self.launch(unit, settings)
        except OPERATION_ERRORS:
            if previous is None:
                raise
            try:
                self.launch(unit, previous)
            except OPERATION_ERRORS:
                raise Refused("Apply and rollback failed; operator check required") from None
            raise Refused("Apply failed; previous settings restored") from None

    def status(self, unit, snapshot=None):
        """`snapshot` is (time taken, {name: info}) shared by a listing; see list_units."""
        item = dict(state="loading", enabled=False, foreign=False, reason="", settings=None,
                    cpus=[], verified=False, instance=None, start_ms=None, memory=None)
        lock = self.locks[unit]
        if not lock.acquire(False):
            return item
        try:
            if snapshot and self.changed.get(unit, -1) >= snapshot[0]:
                snapshot = None  # it was started or stopped after the listing looked
            info = snapshot[1].get(unit.name) if snapshot else inspect(unit.name)
            if info is None or self.leftover(info):
                item["state"] = "stopped"
                try:
                    vacant(unit.port)
                except Refused:
                    item.update(foreign=True, reason="端口被其他进程占用 / Port in use")
                    return item
                try:
                    self.startable(unit)
                except Refused as exc:
                    # The other large model holds the iGPU: that is stopped, not broken. A start says why.
                    if str(exc) != llms.TAKEN:
                        raise
                item["enabled"] = True
                return item
            if info["State"]["Status"] in EXITED or not self.matches(unit, info):
                item.update(state="fault", foreign=True,
                            reason="同名容器与本项目配置不一致，不接管 / Unrecognized container")
                return item
            item.update(state="fault", enabled=True, settings=launch_settings(unit, info))
            if info["State"]["Status"] != "running":
                item["reason"] = f"容器未在运行 / {info['State']['Status']}"
                return item
            cpus = cpulist(info["HostConfig"]["CpusetCpus"]) if info["HostConfig"]["CpusetCpus"] else []
            verify(info, cpus)
            item["cpus"] = cpus
            item["memory"] = monitor.container_memory(info["State"]["Pid"])
            if is_multimodal(unit):
                lost = ovms_extra.missing(self.root, unit.role, unit.device)
                if lost:
                    item["reason"] = ovms_extra.lacking(lost)
                    return item
            answer = ready(unit, bline.headers(bline.key_file(self.root)) if is_bline(unit) else None)
            # A probe that times out says nothing new about a container that has answered before.
            if answer or answer is None and self.answered.get(unit) == info["Id"]:
                cid = self.answered[unit] = info["Id"]
                if not snapshot:  # a listing checks all of them together afterwards
                    require(inspect(unit.name)["Id"] == cid, "Container replaced")
                if age(info) < LOAD_LIMIT[unit.device]:
                    self.start_ms.setdefault(unit, (cid, round(age(info)*1000)))
                seen = self.start_ms.get(unit)
                item.update(state="online", verified=True, instance=cid,
                            start_ms=seen[1] if seen and seen[0] == cid else None)
            elif age(info) < LOAD_LIMIT[unit.device]:
                item["state"] = "loading"
            else:
                item["reason"] = "模型未就绪 / Not ready"
        except OPERATION_ERRORS as exc:
            item.update(state="fault", reason=str(exc) if isinstance(exc, Refused) else "Unit unavailable")
        finally:
            lock.release()
        return item

    def list_units(self):
        """Requests that arrive during a listing share it. Two listings at once would find the unit
        locks held by each other and report every unit as loading. A listing taken before a start
        or stop is not shared: the request waits and takes a new one."""
        while True:
            with self.listing:
                if self.flight is None:
                    result, taken = self.flight = Future(), time.monotonic()
                    break
                other, taken = self.flight
                current = max(list(self.changed.values()), default=-1) < taken
            if current:
                return other.result()
            other.exception()  # only wait for it to end
        try:
            result.set_result(self.survey())
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            with self.listing:
                self.flight = None
        return result.result()

    def survey(self):
        """Status of every unit. One docker process per unit made a CPU spike on every refresh."""
        taken = time.monotonic()
        try:
            snapshot = taken, inspect_all([u.name for u in self.units.values()])
        except OPERATION_ERRORS:  # e.g. a container vanished in between: ask one by one
            snapshot = None
        with ThreadPoolExecutor(max_workers=6) as pool:
            items = dict(zip(self.units, pool.map(lambda u: self.status(u, snapshot), self.units.values())))
        online = [key for key, item in items.items() if item["state"] == "online"]
        if snapshot and online:  # none may have been replaced while its model was being asked
            try:
                again = inspect_all([self.units[key].name for key in online])
            except OPERATION_ERRORS:
                again = {}
            for key in online:
                if again.get(self.units[key].name, {}).get("Id") != items[key]["instance"]:
                    items[key].update(state="fault", verified=False, instance=None,
                                      reason="Container replaced")
        return items

    def request(self, data):
        try:
            if data == {"action": "list"}:
                return dict(ok=True, items=self.list_units())
            require(isinstance(data, dict) and data.keys() == {"action", "id", "confirm", "settings"}
                    and data["action"] in ("start", "stop", "apply") and data["confirm"] is True
                    and isinstance(data["id"], str) and data["id"] in self.units, "Invalid request")
            unit = self.units[data["id"]]
            settings = validate_settings(kind(unit), data["settings"])
            require(self.mutation.acquire(False), "Broker busy")
            try:
                self.changed[unit] = time.monotonic()
                with self.locks[unit]:
                    try:
                        self.change(unit, data["action"], settings)
                    finally:
                        self.changed[unit] = time.monotonic()
            finally:
                self.mutation.release()
            return dict(ok=True, message="已停止 / Stopped" if data["action"] == "stop"
                        else "已启动，模型加载中 / Started, loading")
        except Refused as exc:
            return dict(ok=False, error=str(exc))
        except LOCAL_ERRORS:
            return dict(ok=False, error="Invalid settings or local operation failed")


def handle(conn, broker):
    with conn:
        conn.settimeout(2)
        try:
            _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                return
            with conn.makefile("rb") as stream:
                line = stream.readline(4097)
            require(len(line) <= 4096 and line.endswith(b"\n"), "Invalid frame")
            reply = broker.request(json.loads(line.decode("utf8")))
        except (ValueError, RecursionError, Refused):
            reply = dict(ok=False, error="Invalid request")
        conn.sendall(json.dumps(reply, allow_nan=False).encode()+b"\n")


def serve(path, broker):
    path = path.absolute()
    parent = path.parent
    parent.mkdir(mode=0o700, exist_ok=True)
    st = parent.lstat()
    require(parent.resolve() == parent and stat.S_ISDIR(st.st_mode)
            and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700,
            "Expected private operator-owned 0700 directory")
    drop_stale(path)
    with socket.socket(socket.AF_UNIX) as server, ThreadPoolExecutor(max_workers=4) as pool:
        mask = os.umask(0o177)
        try:
            server.bind(str(path))  # Never takes a socket something still listens on.
        finally:
            os.umask(mask)
        bound = path.lstat()
        try:
            require(stat.S_ISSOCK(bound.st_mode) and bound.st_uid == os.getuid()
                    and stat.S_IMODE(bound.st_mode) == 0o600, "Unsafe broker socket")
            server.listen(8)
            while True:
                conn, _ = server.accept()
                pool.submit(handle, conn, broker)
        finally:
            if os.path.samestat(bound, path.lstat()):
                path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--allow-b70", action="store_true")
    parser.add_argument("--prefix", default="case1", choices=("case1", "case1test"))
    parser.add_argument("--port-offset", type=int, default=0)
    args = parser.parse_args()
    # A service stop must still unlink the socket, or the next start cannot bind it.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    serve(args.socket, Broker(args.weights, args.allow_b70, args.prefix, args.port_offset))
