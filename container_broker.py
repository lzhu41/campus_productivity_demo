"""P1 operator process. Ownership is process-local; never adopt surviving containers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import struct
import subprocess
import threading
import time

import affinity
from deployment_config import validate_settings


OVMS = "sha256:9b750a5cc0cf23190830bdfb6b5ad07997b6cb69a42bf8d2e774cbaaa1d1588f"
VLLM = "vllm/vllm-openai-xpu:v0.35.0@sha256:93ce21e9347e3087b2292dda4b3e3a64aa9b40a1d2155f658d7c4263ea376e6f"
LLM = "Qwen3.6-35B-A3B-AWQ"
ORIGINAL = "case1-b70-35-39127"
LABEL = "campus.p1.owner"
ROLES = {
    "doc": ("embedding", "bge-large-zh-v1.5"),
    "query": ("query", "bge-large-zh-v1.5"),
    "rerank": ("rerank", "bge-reranker-large"),
    "asr": ("whisper", "whisper-large-v3-turbo"),
    "det": ("det", "ppocrv5_det"),
    "rec": ("rec", "ppocrv5_rec"),
}


@dataclass(frozen=True)
class Unit:
    device: str
    role: str
    port: int
    folder: str
    model: str

    @property
    def name(self):
        return f"campus-p1-{self.device.lower()}-{self.role}-{self.port}"


UNITS = {f"{device}/{role}": Unit(device, role, base+i, folder, model)
         for device, base in (("CPU", 39321), ("UHD770", 39421))
         for i, (role, (folder, model)) in enumerate(ROLES.items())}
UNITS["B70/llm"] = Unit("B70", "llm", 39327, LLM, LLM)


class Refused(Exception):
    """Only constant, operator-safe messages."""


LOCAL_ERRORS = (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError,
                AttributeError, RecursionError)
OPERATION_ERRORS = (Refused, *LOCAL_ERRORS)


def require(condition, message):
    if not condition:
        raise Refused(message)


def docker(*args):
    # Explicit local daemon, no inherited Docker context, proxy config or shell.
    result = subprocess.run(
        ["/usr/bin/docker", "--host=unix:///var/run/docker.sock", *args],
        env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LC_ALL": "C"},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    if result.returncode:
        if args[:2] == ("container", "inspect") and re.fullmatch(
                r"Error(?: response from daemon)?: No such (?:object|container): "
                + re.escape(args[-1]), result.stderr.strip()):
            return None
        raise Refused("Local Docker operation failed")
    return result.stdout.strip()


def inspect(name):
    require(name == ORIGINAL or any(u.name == name for u in UNITS.values()), "Unknown unit")
    if name == ORIGINAL:
        return docker("container", "inspect", "--format", "{{.Name}}", name)
    raw = docker("container", "inspect", name)
    if raw is None:
        return None
    info, = json.loads(raw)
    require(info["Name"] == "/"+name, "Container name mismatch")
    return info


def external_b70():
    # Compare the complete deploy.sh invocation: no extra speculative or overriding flags.
    fields = ('[{{json .Name}},{{json .State.Status}},{{json .Config.Image}},'
              '{{json .Config.Entrypoint}},{{json .Config.Cmd}},'
              '{{json (index .NetworkSettings.Ports "8000/tcp")}}]')
    try:
        raw = docker("container", "inspect", "--format", fields, ORIGINAL)
        if not raw:
            return None
        name, status, image, entrypoint, cmd, ports = json.loads(raw)
        if (name != "/"+ORIGINAL or status != "running" or image != VLLM
                or entrypoint != ["vllm", "serve"]
                or ports != [{"HostIp": "127.0.0.1", "HostPort": "39127"}]
                or cmd != ["/model", "--served-model-name", LLM, "--max-model-len", "8192",
                           "--max-num-seqs", "4", "--language-model-only", "--enforce-eager",
                           "--gpu-memory-utilization", "0.88"]):
            return None
        settings = validate_settings("B70", dict(gpu_memory_utilization=.88, max_model_len=8192,
                                                max_num_seqs=4, mtp=False, num_speculative_tokens=0))
        return dict(settings=settings, verified=True)
    except OPERATION_ERRORS:
        return None


def vacant(port):
    with socket.socket() as sock:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
        except OSError:
            raise Refused("Loopback port unavailable") from None


def render(device):
    ids = {"UHD770": {"0xa780", "0x4680"}, "B70": {"0xe223"}}[device]
    matches = []
    for drm in Path("/sys/class/drm").glob("renderD[0-9]*"):
        pci = (drm/"device").resolve(strict=True)
        if ((pci/"vendor").read_text().strip() != "0x8086"
                or (pci/"device").read_text().strip() not in ids):
            continue
        node = Path("/dev/dri")/drm.name
        st = node.lstat()
        require(stat.S_ISCHR(st.st_mode) and (drm/"dev").read_text().strip()
                == f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"
                and re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", pci.name),
                "Unverified DRM device")
        matches.append((node, st.st_gid, pci))
    require(len(matches) == 1, "Missing or ambiguous Intel device")
    return matches[0]


def idle(pci):
    """Require a positive runtime suspend and no open DRM clients, not just low load."""
    cards = [p for p in (pci/"drm").glob("card*") if re.fullmatch(r"card\d+", p.name)]
    require(len(cards) == 1, "Cannot verify B70 card")
    debug = Path("/sys/kernel/debug/dri")/cards[0].name[4:]
    for _ in range(10):
        if (pci/"power/runtime_status").read_text().strip() == "suspended":
            break
        time.sleep(.5)
    lines = (debug/"clients").read_text().strip().splitlines()
    require(pci.name in (debug/"name").read_text() and len(lines) == 1
            and lines[0].split()[:3] == ["command", "pid", "dev"]
            and (pci/"power/runtime_status").read_text().strip() == "suspended",
            "B70 idle not proven")


def model_dir(root, unit):
    folder = (root/"uhd" if unit.device == "UHD770" else root)/unit.folder
    require(folder.resolve(strict=True) == folder and folder.is_dir()
            and not any(c in str(folder) for c in ',\"\r\n'), "Invalid model directory")
    files = list(folder.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in files),
            "Unsafe model tree")
    if unit.device == "B70":
        config = json.loads((folder/"config.json").read_text())
        q = config["quantization_config"]
        require(config["model_type"] == "qwen3_5_moe"
                and config.get("text_config", config)["num_experts"] == 256
                and q["quant_method"] == "compressed-tensors"
                and any(g["weights"]["num_bits"] == 4 and g["weights"]["group_size"] == 32
                        for g in q["config_groups"].values())
                and any(folder.glob("*.safetensors")), "Unexpected B70 model")
    elif unit.role in ("det", "rec"):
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


def verify(info, cpus):
    state = info["State"]
    require(state["Status"] == "running" and state["Pid"] > 0, "Container not running")
    if cpus:
        status = Path(f"/proc/{int(state['Pid'])}/status").read_text()
        allowed = re.search(r"^Cpus_allowed_list:\s*(\S+)", status, re.M)
        require(allowed and cpulist(allowed[1]) == cpus
                and cpulist(info["HostConfig"]["CpusetCpus"]) == cpus
                and affinity.verify(state["Pid"], cpus), "CPU binding mismatch")


def ready(unit):
    llm = unit.device == "B70"
    ocr = unit.role in ("det", "rec")
    path = "/v2/models/"+unit.model if ocr else ("/v1/models" if llm else "/v3/models")
    try:
        for endpoint in ("/health" if llm else "/v2/health/ready", path):
            conn = http.client.HTTPConnection("127.0.0.1", unit.port, timeout=.6)
            try:
                conn.request("GET", endpoint)
                response = conn.getresponse()
                if response.status != 200:
                    return False
                data = response.read(65537)
                if len(data) > 65536:
                    return False
            finally:
                conn.close()
        meta = json.loads(data)
        return meta["name"] == unit.model if ocr else any(r["id"] == unit.model for r in meta["data"])
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError):
        return False


@dataclass
class Owned:
    cid: str
    token: str
    settings: dict
    cpus: list
    start_ms: float | None = None


class Broker:
    def __init__(self, weights, allow_b70=False):
        self.root = weights.resolve(strict=True)
        self.allow_b70 = allow_b70
        self.owned = {}
        self.mutation = threading.Lock()
        self.locks = {unit: threading.Lock() for unit in UNITS.values()}

    def current(self, unit):
        info = inspect(unit.name)
        owned = self.owned.get(unit)
        if info is None:
            self.owned.pop(unit, None)
            return None
        require(owned and info["Id"] == owned.cid
                and info["Config"]["Labels"].get(LABEL) == owned.token, "Unit not owned")
        return info

    def available(self, unit, replacing=False):
        if unit.device == "B70":
            require(self.allow_b70, "B70 disabled by operator")
            require(inspect(ORIGINAL) is None, "Shared B70 container present")
            vacant(39127)
        if not replacing:
            vacant(unit.port)

    def prepare(self, unit, settings):
        folder = model_dir(self.root, unit)
        token = secrets.token_hex(24)
        args = ["create", "--pull=never", "--name", unit.name, "--label", f"{LABEL}={token}",
                "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "-p", f"127.0.0.1:{unit.port}:8000",
                "--mount", f"type=bind,src={folder},dst=/model,readonly,bind-recursive=disabled"]
        cpus = []
        if unit.device == "CPU":
            cpus = sorted(affinity.resolve(settings))
            require(cpus and all(type(n) is int and n >= 0 for n in cpus), "Invalid affinity")
            args += ["--cpuset-cpus", ",".join(map(str, cpus))]
        else:
            node, gid, _ = render(unit.device)
            args += ["--device", str(node), "--group-add", str(gid)]
        if unit.device == "B70":
            args += ["--shm-size", "2g", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
                     "-e", "VLLM_NO_USAGE_STATS=1", VLLM, "/model", "--served-model-name", LLM,
                     "--language-model-only", "--enforce-eager"]
            for key in ("max_model_len", "max_num_seqs", "gpu_memory_utilization"):
                args += ["--"+key.replace("_", "-"), str(settings[key])]
        else:
            args += [OVMS, "--model_path", "/model", "--model_name", unit.model,
                     "--rest_port", "8000", "--rest_workers", "4"]
            if unit.role in ("det", "rec"):
                args += ["--target_device", "CPU" if cpus else "GPU"]
        return args, Owned("", token, settings, cpus)

    def remove(self, unit):
        if self.current(unit) is not None:
            docker("rm", "-f", self.owned[unit].cid)
            require(self.current(unit) is None, "Removal not verified")
        vacant(unit.port)

    def launch(self, unit, args, record):
        begin = time.monotonic()
        self.available(unit)
        if unit.device == "B70":
            idle(render("B70")[2])
        record.cid = docker(*args)
        require(re.fullmatch("[a-f0-9]{64}", record.cid), "Invalid container identity")
        self.owned[unit] = record
        try:
            require(self.current(unit), "Created unit missing")
            if unit.device == "B70":
                idle(render("B70")[2])
                self.available(unit)
            docker("start", record.cid)
            while time.monotonic()-begin < (145 if unit.device == "B70" else 75):
                verify(self.current(unit), record.cpus)
                if ready(unit):
                    verify(self.current(unit), record.cpus)
                    record.start_ms = round((time.monotonic()-begin)*1000, 3)
                    return
                time.sleep(1)
            raise Refused("Model readiness timed out")
        except OPERATION_ERRORS:
            self.remove(unit)
            raise

    def change(self, unit, action, settings):
        info = self.current(unit)
        if action == "stop":
            require(info, "No owned unit")
            self.remove(unit)
            return
        require(not info or action == "apply", "Already started")
        self.available(unit, replacing=bool(info))
        prepared = self.prepare(unit, settings)
        previous = self.owned.get(unit)
        if previous:
            self.remove(unit)
        try:
            self.launch(unit, *prepared)
        except OPERATION_ERRORS:
            if previous and info["State"]["Status"] == "running":
                try:
                    self.launch(unit, *self.prepare(unit, previous.settings))
                except OPERATION_ERRORS:
                    raise Refused("Apply and rollback failed; operator check required") from None
                raise Refused("Apply failed; previous settings restored") from None
            raise

    def status(self, unit):
        item = dict(state="loading", enabled=False, reason="", settings=None, cpus=[],
                    verified=False, instance=None, start_ms=None)
        lock = self.locks[unit]
        if not lock.acquire(False):
            return item
        try:
            info = self.current(unit)
            if info is None:
                item["state"] = "stopped"
                self.available(unit)
                model_dir(self.root, unit)
                if unit.device != "CPU":
                    render(unit.device)
            else:
                record = self.owned[unit]
                item.update(state="fault", enabled=True)
                verify(info, record.cpus)
                require(record.start_ms is not None and ready(unit), "Readiness not verified")
                verify(self.current(unit), record.cpus)
                item.update(state="online", verified=True, settings=record.settings, cpus=record.cpus,
                            instance=record.cid, start_ms=record.start_ms)
            item["enabled"] = True
        except OPERATION_ERRORS as exc:
            if item["state"] == "loading":
                item["state"] = "fault"
            item["reason"] = str(exc) if isinstance(exc, Refused) else "Unit unavailable"
        finally:
            lock.release()
        return item

    def request(self, data):
        try:
            if data == {"action": "list"}:
                with ThreadPoolExecutor(max_workers=7) as pool:
                    external = pool.submit(external_b70)
                    items = dict(zip(UNITS, pool.map(self.status, UNITS.values())))
                    if profile := external.result():
                        items["external_b70"] = profile
                    return dict(ok=True, items=items)
            require(isinstance(data, dict) and data.keys() == {"action", "id", "confirm", "settings"}
                    and data["action"] in ("start", "stop", "apply") and data["confirm"] is True
                    and isinstance(data["id"], str) and data["id"] in UNITS, "Invalid request")
            unit = UNITS[data["id"]]
            settings = validate_settings(unit.device, data["settings"])
            require(self.mutation.acquire(False), "Broker busy")
            try:
                with self.locks[unit]:
                    self.change(unit, data["action"], settings)
            finally:
                self.mutation.release()
            return dict(ok=True, message="Operation verified")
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
    with socket.socket(socket.AF_UNIX) as server, ThreadPoolExecutor(max_workers=4) as pool:
        mask = os.umask(0o177)
        try:
            server.bind(str(path))  # Never unlink an existing socket.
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
    args = parser.parse_args()
    serve(args.socket, Broker(args.weights, args.allow_b70))
