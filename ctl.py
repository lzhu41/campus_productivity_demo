"""Command line control of one workbench, on the machine or over the network.

    python ctl.py status
    python ctl.py start CPU/ov_whisper      (ids as printed by `list`)
    python ctl.py --url http://10.0.0.5:48860 list
    python ctl.py lan on            (on the machine; other computers may open the page after the next update)
    python ctl.py token NEW-TOKEN           (on the machine; `token --clear` removes it)
"""
import argparse
import os
import sys
import urllib.error
from pathlib import Path

from apply import BASE, Page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=BASE)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Folder that holds private/access-token")
    parser.add_argument("command", choices=("status", "list", "start", "stop", "token", "lan"))
    parser.add_argument("value", nargs="?")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()
    if args.command == "lan":
        if args.value not in ("on", "off"):
            parser.error("lan on | off")
        flag = args.root/"private"/"lan"
        if args.value == "off":
            flag.unlink(missing_ok=True)
        else:
            flag.touch()
        return print("下次在 cifa 上点“更新”后生效" + ("；建议同时用 token 设置访问口令" if args.value == "on" else ""))
    if args.command == "token":
        path = args.root/"private"/"access-token"
        if args.clear:
            path.unlink(missing_ok=True)
            return print("已取消访问口令")
        if not args.value or len(args.value) < 6:
            parser.error("口令至少 6 个字符")
        path.touch(mode=0o600)
        path.write_text(args.value)
        return print("已设置访问口令（立即生效，浏览器用户名任意）")
    page = Page(args.root, args.url.rstrip("/")+"/")
    if os.getenv("CAMPUS_TOKEN"):
        import base64
        page.head["Authorization"] = "Basic "+base64.b64encode(("campus:"+os.environ["CAMPUS_TOKEN"]).encode()).decode()
    if args.command == "status":
        info, rows = page.call("platform"), page.call("services")["services"]
        print(info.get("cpu"), "| 版本", info.get("version"), "|",
              sum(r["state"] == "online" for r in rows), "/", len(rows), "在线")
        for row in rows:
            if row["state"] != "stopped":
                print(f"  {row['state']:8} {row['id']}")
    elif args.command == "list":
        for row in page.call("services")["services"]:
            print(f"{row['state']:8} {row['id']:40} {row['model']} {row['precision']} {row['framework']}")
    else:
        if not args.value:
            parser.error("需要服务 id")
        page.head["X-Workspace"] = page.call("session", {})["token"]
        print(page.call("service", dict(id=args.value, action=args.command, confirm=True), timeout=400)["message"])


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        sys.exit(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}")
    except OSError as exc:
        sys.exit(f"连接失败: {exc}")
