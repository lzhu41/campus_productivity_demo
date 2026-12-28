"""Switch this machine to a release that was just unpacked under <root>/releases.

Runs on the machine itself (the hub calls it over SSH). Refuses while something is loading or
being measured, rolls back when the new page does not answer, and restarts the in-process
models that were running, because they end with the web service.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import provision


UNITS = ("campus-unified-broker", "campus-unified-monitor", "campus-unified")
BASE = "http://127.0.0.1:48860/"


class Page:
    def __init__(self, root, base=BASE):
        self.base, self.head = base, {"Content-Type": "application/json", "X-Campus-UI": "1"}
        try:
            token = (root/"private"/"access-token").read_text().strip()
            self.head["Authorization"] = "Basic "+base64.b64encode(("campus:"+token).encode()).decode()
        except OSError:
            pass
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def call(self, path, data=None, timeout=90):
        body = None if data is None else json.dumps(data).encode()
        with self.open(urllib.request.Request(self.base+path, body, self.head), timeout=timeout) as reply:
            return json.load(reply)


def idle(rows):
    """Ids of running in-process models; raises when a restart would interrupt something."""
    busy = [r["id"] for r in rows if r.get("busy") or r["state"] == "loading"]
    if busy:
        raise SystemExit("有任务在运行或模型在加载，稍后再更新: "+", ".join(busy))
    return [(r["id"], r.get("card")) for r in rows
            if r["state"] == "online" and r["name"].startswith(("Runtime ", "GenAI "))]


def point(root, folder):
    link, new = root/"running", root/"running.new"
    new.unlink(missing_ok=True)
    new.symlink_to(folder)
    os.replace(new, link)


def systemctl(*args):
    env = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    subprocess.run(["systemctl", "--user", *args], env=env, check=True)


def answers(page, version, seconds=120):
    end = time.monotonic()+seconds
    while time.monotonic() < end:
        try:
            if page.call("platform", timeout=10).get("version") == version and page.call("services")["services"]:
                return True
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(3)
    return False


def switch(root, folder, write_units, page):
    version = (folder/"VERSION").read_text("utf-8").split()[0]
    try:
        native = idle(page.call("services")["services"])
    except (OSError, ValueError, KeyError):
        native = []
    home = Path.home()/".config/systemd/user"
    if not write_units and not all((home/f"{name}.service").is_file() for name in UNITS):
        raise SystemExit("这台机器的服务还不是持久服务，无法自动更新；没有做任何改动")
    saved = {p: p.read_text() for name in UNITS if (p := home/f"{name}.service").is_file()}
    previous = os.readlink(root/"running") if (root/"running").is_symlink() else None
    point(root, folder)
    if write_units:
        lan = (root/"private"/"lan").exists()
        card = provision.serves_from_card(json.loads((root/"private"/"site.json").read_text("utf-8")))
        for name, command in provision.units(str(root), lan, card).items():
            (home/f"{name}.service").write_text(provision.unit_file(command, str(root/"running")))
    systemctl("daemon-reload")
    systemctl("restart", *UNITS)
    if not answers(page, version):
        for path, text in saved.items():
            path.write_text(text)
        if previous:
            point(root, previous)
        systemctl("daemon-reload")
        systemctl("restart", *UNITS)
        raise SystemExit("新版本页面没有正常响应，已回退到之前的版本")
    print("已切换到", version)
    restore(page, native)


def restore(page, ids):
    if not ids:
        return
    page.head["X-Workspace"] = page.call("session", {})["token"]
    for ident, card in ids:
        try:  # back on the B70 card it ran on
            page.call("service", dict(id=ident, action="start", confirm=True,
                                      **({"settings": {"card": card}} if card is not None else {})), timeout=400)
            print("恢复", ident)
        except OSError as exc:
            print("未能恢复", ident, exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--write-units", action="store_true", help="Machines set up by provision.py")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    switch(args.root.resolve(), folder, args.write_units, Page(args.root.resolve()))
    # Keep the last five releases for manual rollback.
    old = sorted((args.root/"releases").iterdir(), key=lambda p: p.stat().st_mtime)[:-5]
    for path in old:
        if path.resolve() != folder:
            subprocess.run(["rm", "-rf", "--", str(path)], check=False)
    sys.exit(0)
