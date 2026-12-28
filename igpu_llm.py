"""Further language models a machine can serve on its integrated GPU with OVMS.

Each appears on the page where its exported folder is in <root>/models/llm/ (with the graph.pbtxt
that `ovms --configure` wrote). The image is the one it was tested with; nothing is pulled.
"""
from dataclasses import dataclass

TAKEN = "核显上另一个大模型在运行，请先停止 / Stop the other large model on the iGPU first"


@dataclass(frozen=True)
class Variant:
    folder: str
    served: str  # the model name the server answers to
    title: str
    precision: str
    parameters: str
    port: int
    image: str
    framework: str
    alone: bool  # too large to share memory with the machine's other large model


OVMS_2651 = "sha256:aff9d040e3e5157a514763661cb03824a07f77e04b097720bb16391b696dd0a3"
# Qwen4 needs OpenVINO 2027.0, which only the weekly build of 2026-12-21 had
OVMS_WEEKLY = "sha256:c2ef0467b8267fcc779d07502c0e35952fffaa0a93f6ef69b48178a106fb97a8"

VARIANTS = {  # role of the broker's unit: what it serves
    "llm_qwen4": Variant("qwen4-35b-a3b-int4", "Qwen4-35B-A3B-int4", "Qwen4-35B-A3B", "INT4",
                         "35B · A3B (nominal)", 39133, OVMS_WEEKLY, "OVMS 2027.0 weekly", True),
    "llm_9b_int4": Variant("qwen3.5-9b-int4", "Qwen3.5-9B-int4", "Qwen3.5-9B", "INT4",
                           "9B (nominal)", 39131, OVMS_2651, "OVMS 2026.5.1", False),
    "llm_9b_int8": Variant("qwen3.5-9b-int8", "Qwen3.5-9B-int8", "Qwen3.5-9B", "INT8",
                           "9B (nominal)", 39132, OVMS_2651, "OVMS 2026.5.1", False),
}


def ident(role):
    """The service and route choice on the page."""
    return "UHD770/OVMS/"+role


def role_of(name):
    role = name.removeprefix("UHD770/OVMS/")
    return role if name.startswith("UHD770/OVMS/") and role in VARIANTS else None


def folder(weights, role):
    return weights/"llm"/VARIANTS[role].folder


def present(weights, role):
    return (folder(weights, role)/"graph.pbtxt").is_file()


def size(weights, role):
    return sum(p.stat().st_size for p in folder(weights, role).glob("*.bin"))/1e9


def config(role):
    """The [llm] section of a run that uses this model."""
    item = VARIANTS[role]
    return dict(url=f"http://127.0.0.1:{item.port}/v3/chat/completions", model=item.served, stream=True)
