"""Which machine this workbench runs on. Without a file it is the original P1."""
import json
from pathlib import Path


SITE = dict(name="P1", cpu="Intel Core i7-13700", cpu_short="i7-13700", igpu="UHD 770",
            third="B70", dgpu="Arc Pro B70", llm_remote=False, llm_local=False, llm_none=False, llm_variant=None, hub_port=None)


def load(path):
    data = json.loads(Path(path).read_text("utf-8"))
    if not isinstance(data, dict) or not set(data) <= set(SITE):
        raise ValueError("Unknown site field")
    SITE.update(data)
