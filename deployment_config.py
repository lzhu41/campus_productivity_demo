"""Server-owned deployment profiles. Never accept an argv, path or endpoint."""
import json
import math
import socket

from bline import BLINE, BLINE_CONTEXT, environment as bline_environment
from ingest import InputError


VLLM = dict(gpu_memory_utilization=.88, max_model_len=8192, max_num_seqs=4,
            mtp=False, num_speculative_tokens=0, tensor_parallel_size=1, data_parallel_size=1)
MTP_REASON = ("此模型含 MTP 层，但 vLLM 0.35 XPU + Qwen3.6-35B-A3B-AWQ 尚无本机验证；"
              "禁止推测解码 / Not qualified on this XPU stack")
def defaults(device):
    if device == "BLINE":
        return BLINE.copy()
    if device == "CPU":
        return {"mode": "auto"}
    if device == "CARD":  # a small model on a B70: which card, in PCI order
        return {"card": 0}
    return VLLM.copy() if device == "B70" else {}


def validate_settings(device, settings):
    if not isinstance(settings, dict):
        raise InputError("启动配置须为对象 / Invalid settings")
    if device == "CPU":
        from affinity import resolve
        resolve(settings)
    elif device == "BLINE":
        validate_bline(settings)
    elif device == "CARD":
        if settings.keys() != {"card"} or type(settings["card"]) is not int or not 0 <= settings["card"] < 8:
            raise InputError("B70 卡号无效 / Invalid card")
    elif device == "B70":
        if settings.keys() != VLLM.keys():
            raise InputError("仅允许已列出的 vLLM 参数 / Invalid vLLM fields")
        ratio = settings["gpu_memory_utilization"]
        length = settings["max_model_len"]
        seqs = settings["max_num_seqs"]
        tokens = settings["num_speculative_tokens"]
        if (type(ratio) not in (float, int) or not math.isfinite(ratio) or not .5 <= ratio <= .9
                or type(length) is not int or length % 1024 or not 1024 <= length <= 262144
                or type(seqs) is not int or not 1 <= seqs <= 4):
            raise InputError("显存比例 0.50–0.90 · 上下文 1k–256k · 并发序列 1–4")
        tp, dp = settings["tensor_parallel_size"], settings["data_parallel_size"]
        if (type(tp) is not int or tp not in (1, 2, 4) or type(dp) is not int or not 1 <= dp <= 4
                or tp*dp > 8):
            raise InputError("TP 1/2/4 · DP 1–4 · TP×DP 不超过卡数")
        if settings["mtp"] is not False or type(tokens) is not int or tokens != 0:
            raise InputError(MTP_REASON)
    elif device not in ("UHD770", "NPU") or settings:
        raise InputError("不支持此设备配置 / Unsupported device settings")
    return settings.copy()


def validate_bline(settings):
    if settings.keys() != BLINE.keys():
        raise InputError("仅允许已列出的 B-Line 参数 / Invalid B-Line fields")
    cap, reserve = settings["vram_cap_gib"], settings["reserve_gib"]
    pool, context = settings["kv_pool_tokens"], settings["max_context"]
    number = lambda v: type(v) in (float, int) and math.isfinite(v)
    if not number(cap) or cap != 0 and not 8 <= cap <= 32:
        raise InputError("显存预算为 0（不限）或 8–32 GiB")
    if not number(reserve) or not .25 <= reserve <= 28:
        raise InputError("预留显存 0.25–28 GiB")
    for value, most in ((context, BLINE_CONTEXT), (pool, 4*BLINE_CONTEXT)):
        if type(value) is not int or value != 0 and (value % 1024 or not 4096 <= value <= most):
            raise InputError("上下文上限 4k–1024k，缓存总量 4k–4096k（0 为默认）")
    if pool and pool < (context or BLINE_CONTEXT):
        raise InputError("缓存总量不能小于单请求上下文上限（默认 1024k），请同时调小上下文上限")


def plan(item, settings, kind=None):
    kind = kind or item.device
    settings = validate_settings(kind, settings)
    result = dict(id=item.id, device=item.device, model=item.profile[0], framework=item.profile[4],
                  settings=settings, applied=False)
    if kind == "BLINE":
        result["environment"] = bline_environment(settings)
    elif item.device == "CPU":
        from affinity import resolve
        result["cpus"] = resolve(settings)
    elif item.device == "B70" and kind == "B70":
        result["mtp_reason"] = MTP_REASON
        result["arguments"] = {f"--{k.replace('_', '-')}": settings[k]
                               for k in ("gpu_memory_utilization", "max_model_len", "max_num_seqs",
                                         "tensor_parallel_size", "data_parallel_size")}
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
