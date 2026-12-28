"""Qwen4-35B-A3B int4 on the B-Line engine: a second large model for machines with Arc Pro B70.

By default it fills the card(s) with KV cache; its launch settings (deployment_config.BLINE)
leave room for other models. What fits next to it is decided by the free video memory.
The engine, image and checkpoint are third-party (nxtlvltech, Apache-2.0); nothing is pulled.
"""
import os
import secrets


IMAGE_ID = "sha256:a83929977169b188ce3dca05cf6aecdc7774ebff0d39859741592e48335aa696"
ROLE = "bline"
IDENT = "B70/B-Line"  # the service and route choice on the page
BROKER = "B70/bline"  # the broker's unit
PORT = 39128
MODEL = "qwen4-35b-a3b"
FOLDER = "qwen4-35b-a3b-bline"
TITLE = "Qwen4-35B-A3B-B-Line"
# Where the engine's preset for this model looks, with HOME=/tmp.
MOUNT = "/tmp/models/qwen4-35b-a3b-w4"
KEY_MOUNT = "/run/xen/api-key"
# GiB a card must have free for a start: the engine sizes itself to what is left, but not below this
NEED_GIB = 12


# The engine's memory settings; 0 leaves the engine's own choice. reserve's default is the engine's.
BLINE = dict(vram_cap_gib=0, reserve_gib=.25, kv_pool_tokens=0, max_context=0)
BLINE_CONTEXT = 1048576  # what the engine takes for this model when nothing is set


def environment(settings):
    """The engine reads these at start; a setting left at its default is not passed."""
    names = dict(vram_cap_gib="XEN_VRAM_CAP_GIB", reserve_gib="XEN_RESERVE",
                 kv_pool_tokens="XEN_KV_POOL_TOKENS", max_context="XEN_CONTEXT")
    return {name: str(settings[key]) for key, name in names.items() if settings[key] != BLINE[key]}


def present(weights):
    return (weights/FOLDER/"config.json").is_file()


def key_file(weights):
    """The server wants a key once it listens inside a container; made once, kept private."""
    return weights.parent/"private"/"bline-api-key"


def ensure_key(weights):
    path = key_file(weights)
    if not path.is_file():
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            stream.write(secrets.token_hex(24))
    return path


def headers(path):
    try:
        return {"Authorization": "Bearer "+path.read_text().strip()}
    except OSError:
        return {}


def config(weights):
    """The [llm] section of a run that uses this model."""
    return dict(url=f"http://127.0.0.1:{PORT}/v1/chat/completions", model=MODEL, stream=True,
                key_file=str(key_file(weights)))


def container_args(cards, settings=None):
    """Environment and command after the mounts; the same start as tested on one and two cards."""
    env = dict(HOME="/tmp", XEN_HOST="0.0.0.0", XEN_PORT="8000", XEN_MODEL=MOUNT,
               XEN_MODEL_ENV="qwen4-35b-a3b", XEN_Q38_TP=str(cards),
               ZE_AFFINITY_MASK=",".join(map(str, range(cards))))
    if cards > 1:  # works whether or not the cards share a PCIe switch
        env["XEN_P2P_MODE"] = "host"
    env.update(environment(settings or BLINE))
    return [part for item in env.items() for part in ("-e", "=".join(item))]


COMMAND = ["scripts/start-server.sh", "--api-key-file", KEY_MOUNT]
