"""Server-owned deployment profiles. Never accept an argv, path or endpoint."""
import json
import math
import socket

from ingest import InputError


VLLM = dict(gpu_memory_utilization=.88, max_model_len=8192, max_num_seqs=4,
            mtp=False, num_speculative_tokens=0)
MTP_REASON = ("此模型含 MTP 层，但 vLLM 0.35 XPU + Qwen3.6-35B-A3B-AWQ 尚无本机验证；"
              "禁止推测解码 / Not qualified on this XPU stack")
PORTS = dict(doc=39321, query_embedding=39322, rerank=39323, asr=39324, det=39325,
             rec=39326, answer=39327)


def managed_target(device, key):
    role = {"query_embedding": "query", "answer": "llm"}.get(key, key)
    return f"{device}/{role}", PORTS[key] + (100 if device == "UHD770" else 0)


def defaults(device):
    if device == "CPU":
        return {"mode": "auto"}
    return VLLM.copy() if device == "B70" else {}


def validate_settings(device, settings):
    if not isinstance(settings, dict):
        raise InputError("启动配置须为对象 / Invalid settings")
    if device == "CPU":
        from affinity import resolve
        resolve(settings)
    elif device == "B70":
        if settings.keys() != VLLM.keys():
            raise InputError("仅允许已列出的 vLLM 参数 / Invalid vLLM fields")
        ratio = settings["gpu_memory_utilization"]
        length = settings["max_model_len"]
        seqs = settings["max_num_seqs"]
        tokens = settings["num_speculative_tokens"]
        if (type(ratio) not in (float, int) or not math.isfinite(ratio) or not .5 <= ratio <= .9
                or type(length) is not int or length not in (2048, 4096, 8192)
                or type(seqs) is not int or not 1 <= seqs <= 4):
            raise InputError("显存比例 0.50–0.90 · 上下文 2048/4096/8192 · 并发序列 1–4")
        if settings["mtp"] is not False or type(tokens) is not int or tokens != 0:
            raise InputError(MTP_REASON)
    elif device != "UHD770" or settings:
        raise InputError("不支持此设备配置 / Unsupported device settings")
    return settings.copy()


def plan(item, settings):
    settings = validate_settings(item.device, settings)
    result = dict(id=item.id, device=item.device, model=item.profile[0], framework=item.profile[4],
                  settings=settings, applied=False)
    if item.device == "CPU":
        from affinity import resolve
        result["cpus"] = resolve(settings)
    elif item.device == "B70":
        result["mtp_reason"] = MTP_REASON
        result["arguments"] = {f"--{k.replace('_', '-')}": settings[k]
                               for k in ("gpu_memory_utilization", "max_model_len", "max_num_seqs")}
    return result


class Broker:
    def __init__(self, path):
        self.path = path

    def request(self, action, **payload):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(3 if action == "list" else 390)
                conn.connect(str(self.path))
                conn.sendall(json.dumps(dict(action=action, **payload), allow_nan=False).encode()+b"\n")
                with conn.makefile("rb") as stream:
                    data = json.loads(stream.readline(65536))
        except (OSError, ValueError) as exc:
            raise InputError("受管代理不可用，请联系操作者 / Broker unavailable") from exc
        if not isinstance(data, dict) or data.get("ok") is not True:
            raise InputError(data.get("error", "代理拒绝操作 / Broker refused")
                             if isinstance(data, dict) else "Invalid broker reply")
        return data
