"""Platform list and one-click deployment. Runs on the hub host (cifa).

The page has no login: anyone who can open it can add a platform, but only one whose
SSH password they know. The password is used once to install the hub's SSH key and is
never written to disk or logs.
"""
import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import config_page
import model_catalog
import provision

HERE = Path(__file__).resolve().parent
FIRST_PORT = 8847
SOURCE_IP = "10.239.89.51"
USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,23}")

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>平台 / Platforms</title>
<style>body{font:15px/1.6 system-ui,sans-serif;max-width:760px;margin:30px auto;padding:0 16px;color:#162f45}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:6px 8px;border-bottom:1px solid #dde7ee}
form{display:grid;grid-template-columns:9em 1fr;gap:8px;max-width:460px}input,button{font:inherit;padding:6px}
button{grid-column:2}pre{background:#0f2940;color:#dce8f2;padding:10px;max-height:320px;overflow:auto;white-space:pre-wrap}</style>
<h1>平台 / Platforms</h1><p><a href="/config">模型配置 / Models →</a></p><table><thead><tr><th>名称<th>地址<th>状态<th>版本<th><th><th></tr></thead><tbody id="rows"></tbody></table>
<p><button id="all">全部更新到 <span id="latest"></span></button></p>
<h2>添加平台 / Add</h2>
<form id="add"><label>名称</label><input name="name" required maxlength="24" placeholder="358H">
<label>IP</label><input name="host" required placeholder="10.x.x.x"><label>用户名</label><input name="user" required value="intel">
<label>密码</label><input name="password" type="password" autocomplete="off" placeholder="已装过密钥可留空重新部署">
<button>一键部署 / Deploy</button></form><p id="msg" role="status"></p>
<p><small>目标机器装好 Ubuntu 24.04、能用密码 SSH 登录且该用户有 sudo 权限即可：内核、核显/独显/NPU 驱动、docker、Python 会自动安装（缺内核时会自动重启一次）。密码只用于安装本机的 SSH 密钥和本次部署的 sudo，不保存。部署哪些模型按“模型配置”页的表执行，磁盘需求随所选模型变化（全选时 B70 平台约 140 GB，其他约 100 GB）。</small></p>
<pre id="log" hidden></pre>
<script>
const $=s=>document.querySelector(s);let picked=null;
function cell(text){const td=document.createElement('td');td.textContent=text;return td}
async function load(){
 const list=await (await fetch('/status',{cache:'no-store'})).json();
 $('#rows').replaceChildren(...list.map(p=>{
  const tr=document.createElement('tr'),link=document.createElement('td'),log=document.createElement('td');
  tr.append(cell(p.name),cell(p.host),cell(p.state));
  if(p.state==='就绪'){const a=document.createElement('a');a.href=`${location.protocol}//${location.hostname}:${p.port}/`;a.textContent='打开';link.append(a)}
  if(p.log.length){const b=document.createElement('button');b.textContent='日志';b.onclick=()=>{picked=p.name;load()};log.append(b)}
  const act=document.createElement('td'),u=document.createElement('button');
  u.textContent='更新';u.disabled=p.state!=='就绪'||!!p.job;u.onclick=()=>update([p.name]);act.append(u);
  tr.append(cell(p.job||p.version||'?'),act,link,log);return tr;
 }));
 $('#latest').textContent=list[0]?.latest||'';
 $('#all').onclick=()=>update(list.filter(p=>p.state==='就绪'&&p.version!==p.latest).map(p=>p.name));
 const p=list.find(p=>p.name===picked);$('#log').hidden=!p;if(p)$('#log').textContent=p.log.join('\\n');
}
async function update(names){
 if(!names.length){$('#msg').textContent='都已是最新版本';return}
 if(!confirm(`更新 ${names.join('、')}？页面服务会重启约一分钟，正在运行的测试会被打断。`))return;
 const r=await fetch('/update',{method:'POST',headers:{'Content-Type':'application/json','X-Campus-UI':'1'},body:JSON.stringify({names})});
 $('#msg').textContent=r.ok?'已开始更新，点“日志”看进度':(await r.json()).error;
 if(r.ok)picked=names[0];load();
}
$('#add').onsubmit=async e=>{
 e.preventDefault();const data=Object.fromEntries(new FormData(e.target));
 $('#msg').textContent='提交中…';
 const r=await fetch('/add',{method:'POST',headers:{'Content-Type':'application/json','X-Campus-UI':'1'},body:JSON.stringify(data)});
 const body=await r.json();$('#msg').textContent=r.ok?'已开始部署，下面是进度':body.error;
 if(r.ok){picked=data.name;e.target.password.value=''}load();
};
load();setInterval(load,4000);
</script></html>"""


class Hub:
    def __init__(self, data):
        self.path = data/"platforms.json"
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.logs = {}
        self.jobs = {}  # name -> "等待更新" / "更新中" / last result
        self.seen = {}  # name -> (when, version the page reports)
        self.models = data/"models.json"  # the model table edited on /config
        self.probing = False
        try:
            self.installed = json.loads((data/"installed.json").read_text("utf-8"))
        except (OSError, ValueError):
            self.installed = {}  # name -> dict(kind=..., ids=[...]), as last looked at
        try:
            self.items = json.loads(self.path.read_text("utf-8"))
        except FileNotFoundError:
            self.items = []
        for item in self.items:
            if item["state"] == "部署中":
                item["state"] = "中断，请重新部署"

    def save(self):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), "utf-8")
        temporary.replace(self.path)

    def table(self):
        """What the model page shows."""
        with self.lock:
            platforms = []
            for p in self.items:
                seen = self.installed.get(p["name"], {})
                platforms.append(dict(name=p["name"], source=p["host"] == SOURCE_IP, kind=seen.get("kind"),
                                      ids=seen.get("ids"), job=self.jobs.get(p["name"]) in ("等待更新", "更新中")
                                      and self.jobs[p["name"]] or ""))
        items = [{k: v for k, v in e.items() if k != "parts"} for e in model_catalog.ITEMS]
        return dict(items=items, platforms=platforms, config=model_catalog.load(self.models), probing=self.probing)

    def save_table(self, config):
        config = model_catalog.clean(config)
        temporary = self.models.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, ensure_ascii=False, indent=1), "utf-8")
        temporary.replace(self.models)

    def look(self, entry):
        """Record which of the table's models a platform has."""
        target = f"{entry['user']}@{entry['host']}"
        try:
            if entry["host"] == SOURCE_IP:  # everything is copied from here
                seen = dict(kind="b70", ids=[e["id"] for e in model_catalog.ITEMS if "b70" in e["kinds"]])
            else:
                root = provision.run(target, "echo $HOME", timeout=40).strip()+"/"+provision.DEST
                seen = dict(kind="b70" if provision.has_b70(target) else "igpu",
                            ids=provision.present(target, root, model_catalog.ITEMS))
        except (provision.Failed, subprocess.SubprocessError, OSError):
            return  # unreachable now; keep what was seen before
        with self.lock:
            self.installed[entry["name"]] = seen
            (self.path.parent/"installed.json").write_text(json.dumps(self.installed, ensure_ascii=False), "utf-8")

    def probe(self):
        with self.lock:
            if self.probing:
                return
            self.probing = True
            entries = [dict(p) for p in self.items if p["state"] == "就绪"]

        def work():
            try:
                for entry in entries:
                    self.look(entry)
            finally:
                self.probing = False
        threading.Thread(target=work, daemon=True).start()

    def platforms(self):
        with self.lock:
            return [dict(name=p["name"], port=p["port"]) for p in self.items if p["state"] == "就绪"]

    def reorder(self, names):
        """Put the named platforms in this order; any not named keep their places at the end."""
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
            raise ValueError("顺序格式不对")
        with self.lock:
            rank = {name: n for n, name in enumerate(names)}
            self.items.sort(key=lambda p: rank.get(p["name"], len(rank)))
            self.save()

    def status(self, address="127.0.0.1"):
        with self.lock:
            items = [dict(p) for p in self.items]
        latest = provision.version()
        for p in items:
            name = p["name"]
            when, version = self.seen.get(name, (0, None))
            if p["state"] == "就绪" and time.monotonic()-when > 20:
                version = page_version(address, p["port"])
                self.seen[name] = (time.monotonic(), version)
            job = self.jobs.get(name, "")
            p.update(log=list(self.logs.get(name, ())), version=version, latest=latest,
                     job="" if job == "完成" else job)
        return items

    def queue(self, names):
        """Reserve the named platforms for an update; one run at a time."""
        with self.lock:
            if not isinstance(names, list) or not names:
                raise ValueError("没有可更新的平台")
            if any(job in ("等待更新", "更新中") for job in self.jobs.values()) or any(
                    p["state"] == "部署中" for p in self.items):
                raise ValueError("另一个部署或更新正在进行")
            entries = [p for name in names for p in self.items if p["name"] == name and p["state"] == "就绪"]
            if len(entries) != len(names):
                raise ValueError("平台不存在或未就绪")
            for p in entries:
                self.jobs[p["name"]] = "等待更新"
        return entries

    def reserve(self, name, host, user):
        """Validate and record a deployment; returns the entry to deploy."""
        if not NAME.fullmatch(name) or not USER.fullmatch(user):
            raise ValueError("名称或用户名格式不对")
        try:
            address = str(ipaddress.IPv4Address(host))
        except ValueError:
            raise ValueError("请填写 IPv4 地址") from None
        if address == SOURCE_IP or name == "P1":
            raise ValueError("Core 13700+1xB70 是模型来源，不能重复部署")
        with self.lock:
            if any(p["state"] == "部署中" for p in self.items):
                raise ValueError("另一个平台正在部署")
            if any(job in ("等待更新", "更新中") for job in self.jobs.values()):
                raise ValueError("正在更新平台，稍后再添加")
            same = next((p for p in self.items if p["host"] == address), None)
            if any(p["name"] == name and p is not same for p in self.items):
                raise ValueError("名称已被使用")
            if same:
                if same["name"] != name or same["user"] != user:
                    raise ValueError("这台机器已添加为 "+same["name"])
                entry = same
            else:
                used = {p["port"] for p in self.items}
                port = next(n for n in range(FIRST_PORT, FIRST_PORT+40) if n not in used and n != 8850)
                entry = dict(id="p"+address.replace(".", "-"), name=name, host=address, user=user,
                             port=port, state="")
                self.items.append(entry)
            entry["state"] = "部署中"
            self.save()
        return entry

    def finish(self, entry, state):
        with self.lock:
            entry["state"] = state
            self.save()


def authorize(target, password):
    """Prove the password works, then install the hub's public key with it."""
    env = dict(os.environ, SSHPASS=password)
    only_password = ["-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password",
                     "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
                     "-o", "NumberOfPasswordPrompts=1"]
    for command in (["ssh", *only_password, target, "true"], ["ssh-copy-id", *only_password[4:], target]):
        if subprocess.run(["sshpass", "-e", *command], env=env, capture_output=True, timeout=60).returncode:
            raise ValueError("用户名或密码不对，或机器连不上")


def key_works(target):
    return not subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", target, "true"],
                              capture_output=True, timeout=60).returncode


def page_version(address, port):
    """The release a platform page reports, or why it cannot be read."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{address}:{port}/platform", timeout=3) as reply:
            return json.load(reply).get("version", "旧版")
    except urllib.error.HTTPError as exc:
        return "需口令" if exc.code == 401 else "旧版"
    except (OSError, ValueError):
        return "离线"


def update(hub, entries, models=False):
    for entry in entries:
        name = entry["name"]
        log = hub.logs[name] = deque(maxlen=200)
        hub.jobs[name] = "更新中"
        result = "更新失败，看日志"
        try:
            process = subprocess.Popen(
                [sys.executable, "-u", str(HERE/"update.py"), "--host", f"{entry['user']}@{entry['host']}",
                 "--name", name, *(["--models", str(hub.models)] if models else [])],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.append(line.rstrip())
            if process.wait() == 0:
                result = "完成"
        finally:
            hub.jobs[name] = result
            hub.seen.pop(name, None)
            hub.look(entry)


def deploy(hub, entry, hub_port, password=""):
    log = hub.logs[entry["name"]] = deque(maxlen=200)
    state = "失败"
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", str(HERE/"provision.py"), "--host", f"{entry['user']}@{entry['host']}",
             "--id", entry["id"], "--name", entry["name"], "--port", str(entry["port"]),
             "--hub-port", str(hub_port), "--models", str(hub.models)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=dict(os.environ, CAMPUS_SUDO_PASSWORD=password) if password else None)
        for line in process.stdout:
            log.append(line.rstrip())
        if process.wait() == 0:
            state = "就绪"
    finally:
        hub.finish(entry, state)
        hub.look(entry)


class Handler(BaseHTTPRequestHandler):
    timeout = 90

    def log_message(self, *args):
        pass

    def send(self, status, data, mime="application/json", cors=False):
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        if cors:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status, value, cors=False):
        self.send(status, json.dumps(value, ensure_ascii=False).encode(), cors=cors)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html")
        if self.path == "/config":
            return self.send(200, config_page.PAGE.encode(), "text/html")
        if self.path == "/models":
            return self.reply(200, self.server.hub.table())
        if self.path == "/platforms":
            return self.reply(200, self.server.hub.platforms(), cors=True)
        if self.path == "/status":
            return self.reply(200, self.server.hub.status(self.server.server_address[0]))
        self.reply(404, dict(error="Not found"))

    def workbench_origin(self):
        """The origin of a workbench page: this host on another port."""
        origin = self.headers.get("Origin", "")
        mine = urlsplit("//"+self.headers.get("Host", "")).hostname
        return origin if mine and urlsplit(origin).hostname == mine else None

    def do_OPTIONS(self):
        # Only the tag order may be changed from a workbench page, and only one on this host.
        origin = self.workbench_origin()
        if self.path != "/order" or not origin:
            return self.reply(403, dict(error="Forbidden"))
        self.send_response(204)
        for key, value in (("Access-Control-Allow-Origin", origin), ("Access-Control-Allow-Methods", "POST"),
                           ("Access-Control-Allow-Headers", "Content-Type, X-Campus-UI")):
            self.send_header(key, value)
        self.end_headers()

    def order(self):
        origin = self.workbench_origin()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not origin or self.headers.get("X-Campus-UI") != "1" or not 0 < size <= 4096:
                return self.reply(403, dict(error="Forbidden"))
            data = json.loads(self.rfile.read(size))
            self.server.hub.reorder(data["names"])
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply(400, dict(error=str(exc)))
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.end_headers()

    def start_update(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError("请求过大")
            data = json.loads(self.rfile.read(size))
            entries = self.server.hub.queue(data["names"])
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply(400, dict(error=str(exc)))
        threading.Thread(target=update, args=(self.server.hub, entries, data.get("models") is True), daemon=True).start()
        self.reply(202, dict(ok=True))

    def edit_table(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("请求过大")
            data = json.loads(self.rfile.read(size))
            if self.path == "/probe":
                self.server.hub.probe()
            else:
                self.server.hub.save_table(data)
        except (ValueError, OSError) as exc:
            return self.reply(400, dict(error=str(exc)))
        self.reply(200, dict(ok=True))

    def do_POST(self):
        if self.path == "/order":
            return self.order()
        if self.path == "/update" and self.headers.get("X-Campus-UI") == "1":
            return self.start_update()
        if self.path in ("/models", "/probe") and self.headers.get("X-Campus-UI") == "1":
            return self.edit_table()
        # The custom header cannot be sent cross-site without a preflight, which /add never grants.
        if self.path != "/add" or self.headers.get("X-Campus-UI") != "1":
            return self.reply(403, dict(error="Forbidden"))
        hub, entry = self.server.hub, None
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError("请求过大")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not all(isinstance(data.get(k), str)
                                                     for k in ("name", "host", "user", "password")):
                raise ValueError("字段不完整")
            name, host, user, password = (data[k] for k in ("name", "host", "user", "password"))
            known = any(p["host"] == host and p["user"] == user for p in hub.status())
            entry = hub.reserve(name.strip(), host.strip(), user.strip())
            target = f"{entry['user']}@{entry['host']}"
            if password:
                authorize(target, password)
            elif not (known and key_works(target)):
                # A new platform always needs its password, even if some key already works.
                raise ValueError("请填写密码")
        except (ValueError, subprocess.SubprocessError, OSError) as exc:
            if entry:
                hub.finish(entry, "失败")
                with hub.lock:
                    if entry["name"] not in hub.logs:
                        hub.items.remove(entry)
                        hub.save()
            return self.reply(400, dict(error=str(exc)))
        threading.Thread(target=deploy, args=(hub, entry, self.server.server_port, password), daemon=True).start()
        self.reply(202, dict(ok=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8850)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.hub = Hub(args.data)
        server.serve_forever()
