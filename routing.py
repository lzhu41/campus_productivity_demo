"""Server-owned devices: no endpoint or filesystem names from the browser."""
from copy import deepcopy
from filecmp import cmp
from urllib.parse import urlsplit


ROLES = {"doc": "embedding", "query_embedding": "query", "rerank": "rerank",
         "asr": "whisper", "det": "det", "rec": "rec"}
FIXED = {"plan": "B70", "terms": "B70", "answer": "B70",
         "calendar": "CPU", "index": "CPU", "recall": "CPU"}


# Port blocks of the small models, in multiples of --uhd-port-offset.
SHIFT = {"UHD770": 1, "B70": 2}


def endpoint(cfg, key):
    if key in ("rec", "det"):
        return cfg["ocr"], key
    return cfg["query" if key == "query_embedding" else key], "url"


def devices(mode, config, root, offset, card=False):
    choices = {k: [v if mode == "external" or v == "CPU" else "CPU"] for k, v in FIXED.items()}
    choices.update({key: ["CPU"] for key in ROLES})
    if not offset or mode == "demo":
        return choices
    if not root or offset < 1:
        raise ValueError("UHD routing requires --weights and a positive offset")
    for key, folder in ROLES.items():
        cfg, field = endpoint(config, key)
        url = urlsplit(cfg.get(field, ""))
        if url.hostname != "127.0.0.1" or not url.port or url.port+offset > 65535:
            continue
        original = root / folder
        files = [p for p in original.rglob("*") if p.suffix in (".xml", ".bin")]
        try:
            matched = files and all(cmp(p, root / "uhd" / folder / p.relative_to(original), shallow=False)
                                    for p in files)
        except OSError:
            matched = False
        if matched:
            choices[key].append("UHD770")
            if card:  # The same GPU graphs serve the discrete card from another port.
                choices[key].append("B70")
    return choices


def freeze(config, choices, route, offset):
    if not isinstance(route, dict) or set(route) != set(choices):
        raise ValueError("设备组合不完整 / Incomplete route")
    frozen = deepcopy(config)
    for key, device in route.items():
        if device not in choices[key]:
            raise ValueError("设备未部署 / Device unavailable")
        if device in SHIFT and key in ROLES:  # The large model keeps its own endpoint.
            cfg, field = endpoint(frozen, key)
            url = urlsplit(cfg[field])
            cfg[field] = url._replace(netloc=f"127.0.0.1:{url.port+offset*SHIFT[device]}").geturl()
    return frozen
