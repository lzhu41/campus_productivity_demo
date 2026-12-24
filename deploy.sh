#!/usr/bin/env bash
set -euo pipefail
# Run one model per invocation; expose only a loopback REST port.
role=${1:?doc query rerank asr det rec core-llm b70}
dir=$(realpath -e "${2:?model directory}")
port=${3:?host port}
target=${4:-CPU}
image=openvino/model_server:2026.5.0-gpu
devices=()
case "$role" in
  doc|query) task=embeddings; name=bge-large-zh-v1.5 ;;
  rerank) task=rerank; name=${RERANK_MODEL:-bge-reranker-large}
    case "$name" in bge-reranker-large|bge-reranker-base|bge-reranker-v2-m3) ;; *) exit 2;; esac ;;
  asr) task=speech2text; name=whisper-large-v3-turbo ;;
  det|rec) task=ir; name=ppocrv5_$role ;;
  core-llm) task=text_generation; name=${CORE_MODEL:?set Core OVMS model name} ;;
  b70|b70-35) target=B70 ;;
  *) exit 2 ;;
esac
if [[ "$target" != CPU ]]; then
  node=$(realpath -e "${RENDER_NODE:?set PCI by-path render device}")
  [[ "$node" == /dev/dri/renderD* && -c "$node" ]] || exit 2
  pci=/sys/class/drm/${node##*/}/device
  [[ $(<"$pci/vendor") == 0x8086 ]] || exit 2
  case "$role:$target:$(<"$pci/device")" in
    b70:B70:0xe223|b70-35:B70:0xe223) ;;
    *:UHD770:0xa780|*:UHD770:0x4680) target=GPU ;;
    *) echo "Device mismatch: refusing to start" >&2; exit 2 ;;
  esac
  devices=(--device "$node" --group-add "$(stat -c %g "$node")")
fi
opts=(--rm --name "case1-$role-$port" --user "$(id -u):$(id -g)" "${devices[@]}")
if [[ "$target" == B70 ]]; then
  name=Qwen3.6-27B-AWQ
  if [[ "$role" == b70-35 ]]; then name=Qwen3.6-35B-A3B-AWQ; fi
  python3 - "$dir/config.json" "$role" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
q = c.get("quantization_config", {})
t = c.get("text_config", c)
if sys.argv[2] == "b70-35":
    groups = q.get("config_groups", {}).values()
    if not (c.get("model_type") == "qwen3_5_moe" and t.get("num_experts") == 256
            and q.get("quant_method") == "compressed-tensors"
            and any(g["weights"]["num_bits"] == 4 and g["weights"]["group_size"] == 32 for g in groups)
            and "qwen3.6-35b-a3b" in sys.argv[1].lower()):
        sys.exit("Expected Qwen3.6-35B-A3B INT4 g32")
elif not (c.get("model_type") == "qwen3_5" and t.get("num_hidden_layers") == 64
        and t.get("hidden_size") == 5120 and q.get("bits") == 4 and q.get("quant_method") == "awq"
        and "qwen3.6-27b" in sys.argv[1].lower()):
    sys.exit("Expected Qwen3.6-27B AWQ INT4")
PY
  image=vllm/vllm-openai-xpu:v0.35.0@sha256:93ce21e9347e3087b2292dda4b3e3a64aa9b40a1d2155f658d7c4263ea376e6f
  exec docker run "${opts[@]}" --shm-size 2g -p "127.0.0.1:$port:8000" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -v "$dir:/model:ro" "$image" \
    /model --served-model-name "$name" --max-model-len 8192 --max-num-seqs 4 \
    --language-model-only --enforce-eager --gpu-memory-utilization 0.88
fi
runtime=()
if [[ "$task" != ir ]]; then
  extra=()
  if [[ "$task" == embeddings ]]; then extra=(--pooling CLS --normalize true --truncate true); fi
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$dir:/model" "$image" \
    --configure --model_path /model --task "$task" --target_device "$target" "${extra[@]}"
else
  runtime=(--target_device "$target")
fi
exec docker run "${opts[@]}" -p "127.0.0.1:$port:8000" -v "$dir:/model:ro" "$image" \
  --model_path /model --model_name "$name" "${runtime[@]}" --rest_port 8000 --rest_workers 4
