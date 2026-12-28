#!/usr/bin/env bash
# Prepare on the hub host what deployments copy: the models into model_barn (fill_barn.py, which also
# writes barn.json) and the container images into <bundle>/images. The machines named here only supply
# what the hub host lacks. Safe to run again: what is already there is kept.
#   bash collect_models.sh <bundle folder>
set -euo pipefail
out=$(mkdir -p "$1/images" && cd "$1" && pwd)
SSH="ssh -n -o BatchMode=yes"
P1=intel@10.239.89.51 MID=intel@10.239.89.33

save() {  # save <host, or - for this one> <image> <file name>
  [[ -f $out/images/$3 ]] && return 0
  if [[ $1 == - ]]; then docker save "$2"; else $SSH "$1" "docker save $2"; fi > "$out/images/$3.partial"
  # An archive of a few KB lists an image but holds none of its layers.
  (( $(stat -c %s "$out/images/$3.partial") > 100000000 )) || { echo "image $3 is empty" >&2; return 1; }
  mv "$out/images/$3.partial" "$out/images/$3"
  echo "image $3 $(du -sh "$out/images/$3" | cut -f1)"
}

save - openvino/model_server:2026.5.0-gpu ovms-2026.5.0.tar
save - bline:ad1405d-neo26.44 bline.tar
save $P1 vllm/vllm-openai-xpu:v0.35.0 vllm-xpu-0.35.0.tar
save $MID sha256:aff9d040e3e5157a514763661cb03824a07f77e04b097720bb16391b696dd0a3 ovms-2026.5.1.tar
# saved by name: by id the weekly build came out without its layers
save - autobench/model_server:2027.0.0-24452-weekly1221 ovms-weekly.tar
python3 "$(dirname "$0")/fill_barn.py"
echo collected
