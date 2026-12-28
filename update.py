"""Bring one deployed machine up to the code next to this file. Runs on the hub host (cifa)."""
import argparse
import subprocess
import sys

import provision
from provision import Failed, run, step


def update(host, name="", models=None):
    by_hand = host == provision.HAND_BUILT
    step("检查目标机器")
    if by_hand:
        root = provision.HAND_ROOT
    else:
        root = run(host, "echo $HOME").strip()+"/"+provision.DEST
    step(f"复制代码（版本 {provision.version()}）")
    folder = provision.copy_code(host, root)
    if not by_hand:
        provision.copy_models(host, root)
        provision.copy_datasets(host, root)
    if models:  # asked for on the hub's model page
        provision.install_models(host, root, models, name, provision.has_b70(host))
    if models or not by_hand:
        provision.prepare_ovms(host, root, folder)
    step("切换版本并重启页面服务")
    units = "" if by_hand else " --write-units"
    print(run(host, f"cd {folder} && {root}/.venv/bin/python apply.py --root {root}{units}",
              timeout=1500).strip(), flush=True)
    step("完成")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="user@ip")
    parser.add_argument("--name", default="", help="the platform's name in the model table")
    parser.add_argument("--models", help="the hub's model table (JSON)")
    args = parser.parse_args()
    try:
        update(args.host, args.name, args.models)
    except (Failed, subprocess.SubprocessError, OSError) as exc:
        sys.exit(f"更新失败: {exc}")
