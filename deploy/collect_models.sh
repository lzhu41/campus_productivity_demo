#!/usr/bin/env bash
# The iGPU large models and their OVMS images exist only on the machines they were set up on.
# Collect them into the bundle once, on the hub host, so later deployments need only cifa and P1.
#   bash collect_models.sh <bundle folder>
set -euo pipefail
out=$(mkdir -p "$1/models" "$1/images" && cd "$1" && pwd)
SSH="ssh -o BatchMode=yes"
model() {  # model <host> <folder on it> <name in the bundle>
  [[ -d $out/models/$3 ]] && return 0
  rm -rf "$out/models/$3.partial" && mkdir -p "$out/models/$3.partial"
  $SSH "$1" "tar -C \"\$(readlink -f $2)\" -cf - ." | tar -C "$out/models/$3.partial" -xf -
  mv "$out/models/$3.partial" "$out/models/$3"
  echo "model $3 $(du -sh "$out/models/$3" | cut -f1)"
}
image() {  # image <host> <image id> <file name>
  [[ -f $out/images/$3 ]] && return 0
  $SSH "$1" "docker save $2" > "$out/images/$3.partial"
  mv "$out/images/$3.partial" "$out/images/$3"
  echo "image $3 $(du -sh "$out/images/$3" | cut -f1)"
}
MID=intel@10.239.89.33 BIG=intel@10.239.89.47
model $MID campus_demo/models/llm/qwen3.5-9b-int4 qwen3.5-9b-int4
model $MID campus_demo/models/llm/qwen3.5-9b-int8 qwen3.5-9b-int8
image $MID sha256:aff9d040e3e5157a514763661cb03824a07f77e04b097720bb16391b696dd0a3 ovms-2026.5.1.tar
model $BIG campus_demo/models/llm/qwen4-35b-a3b-int4 qwen4-35b-a3b-int4
model $BIG campus_demo/models/uhd/llm qwen3.6-35b-igpu
image $BIG sha256:c2ef0467b8267fcc779d07502c0e35952fffaa0a93f6ef69b48178a106fb97a8 ovms-weekly.tar
echo collected
