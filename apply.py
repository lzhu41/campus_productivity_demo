"""Switch this machine to a release that was just unpacked under <root>/releases.

Runs on the machine itself (the hub calls it over SSH). Refuses while something is loading or
being measured or when it cannot tell, rolls back when the switch fails or the new page does not answer, and restarts the in-process
models that were running, because they end with the web service.
"""
import argparse
import base64
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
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


def active():
    """Whether the web service runs. Only a unit that is certainly down (or not there yet) has no
    task and no in-process model to lose; anything that cannot be told stops the update."""
    env = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    try:
        done = subprocess.run(["systemctl", "--user", "show", "campus-unified", "-p", "LoadState", "-p", "ActiveState"],
                              env=env, capture_output=True, text=True, timeout=60)
        state = dict(line.split("=", 1) for line in done.stdout.split() if "=" in line) if not done.returncode else {}
    except (OSError, subprocess.SubprocessError):
        state = {}
    load, current = state.get("LoadState"), state.get("ActiveState")
    if current == "active":
        return True
    if current in ("inactive", "failed") and load in ("loaded", "not-found"):
        return False
    raise SystemExit(f"无法确认页面服务状态（{load or '?'}/{current or '?'}），停止更新；没有做任何改动")


def maintenance(page, action):
    """Keep the running page from taking a task while it is switched; an older page cannot be asked."""
    try:
        reply = page.call("maintenance", dict(action=action))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        if exc.code == 409:
            raise SystemExit("有任务在运行，稍后再更新；没有做任何改动")
        raise
    if action == "begin" and reply.get("held") is not True:
        raise ValueError("the page did not confirm the hold")
    return True


def release(page, held):
    if held:
        try:
            maintenance(page, "end")
        except (OSError, ValueError, http.client.HTTPException):
            print("未能解除维护状态，页面会在超时后自行解除")


def quiet(page):
    """(in-process models to restore, whether the page is held). A running page that cannot be
    shown to be idle is left alone."""
    if not active():
        return [], False
    held = False
    try:
        held = maintenance(page, "begin")
        rows = page.call("services")["services"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("no service list")
        found = idle(rows)
        if not held:
            print("旧版页面没有维护接口：只按当前快照判断空闲，此后到重启前进入的任务会被打断")
        return found, held
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        release(page, held)
        raise SystemExit(f"无法确认页面空闲（{type(exc).__name__}），停止更新；没有做任何改动")
    except BaseException:
        release(page, held)
        raise


def switch(root, folder, write_units, page):
    version = (folder/"VERSION").read_text("utf-8").split()[0]
    home = Path.home()/".config/systemd/user"
    if not write_units and not all((home/f"{name}.service").is_file() for name in UNITS):
        raise SystemExit("这台机器的服务还不是持久服务，无法自动更新；没有做任何改动")
    native, held = quiet(page)
    try:  # everything that will be written is ready before anything changes
        saved = {p: p.read_text() for name in UNITS if (p := home/f"{name}.service").is_file()}
        previous = os.readlink(root/"running") if (root/"running").is_symlink() else None
        files = {}
        if write_units:
            lan = (root/"private"/"lan").exists()
            card = provision.serves_from_card(json.loads((root/"private"/"site.json").read_text("utf-8")))
            files = {home/f"{name}.service": provision.unit_file(command, str(root/"running"))
                     for name, command in provision.units(str(root), lan, card).items()}
    except BaseException:
        release(page, held)
        raise
    try:
        point(root, folder)
        for path, text in files.items():
            path.write_text(text)
        systemctl("daemon-reload")
        systemctl("restart", *UNITS)
        if not answers(page, version):
            raise RuntimeError("新版本页面没有正常响应")
    except BaseException as exc:
        problems = rollback(root, previous, saved, files, page)
        if not problems:
            restore(page, native)
        raise SystemExit(f"切换失败（{str(exc)[:200] or type(exc).__name__}），"
                         + (f"回退也失败，需要人工处理: {'; '.join(problems)}" if problems else "已回退到之前的版本"))
    print("已切换到", version)
    restore(page, native)


def rollback(root, previous, saved, written, page):
    """Put back the pointer and the unit files and start the old services; returns what failed."""
    problems = []

    def attempt(what, work):
        try:
            work()
        except Exception as exc:  # the other steps still have to be tried
            problems.append(f"{what}: {type(exc).__name__} {str(exc)[:100]}")

    for path, text in saved.items():
        attempt(path.name, lambda: path.write_text(text))
    for path in written:
        if path not in saved:
            attempt(path.name, lambda: path.unlink(missing_ok=True))
    attempt("running", lambda: point(root, previous) if previous else (root/"running").unlink(missing_ok=True))
    attempt("daemon-reload", lambda: systemctl("daemon-reload"))
    attempt("restart", lambda: systemctl("restart", *UNITS))

    def old_page():
        version = ((root/previous)/"VERSION").read_text("utf-8").split()[0]
        if not answers(page, version):
            raise RuntimeError("旧版本页面没有正常响应")
    if previous:
        attempt("旧版本检查", old_page)
    return problems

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
