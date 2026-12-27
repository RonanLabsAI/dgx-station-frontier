#!/usr/bin/env bash
# Called by start.sh after preflight.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
cd "$kit"
base="$kit/../ling33-flash-dgx-stations"
tag=${1:-gb}
k=${DRAFT:-4}
[[ $k == 3 || $k == 4 || $k == 5 ]]
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]]
spec=$(printf '{"method":"dspark","model":"/dspark","num_speculative_tokens":%s,"attention_backend":"TRITON_MLA"}' "$k")
mkdir -p "$kit/$tag"
extra=()
if [[ ${PEER:-0} == 1 ]]; then
  extra+=(-e PEER=1 -e E3_CONFIG=/model/config.json -e E3_SHM=/dev/shm/ling33-local -e E3_MAX_ROWS=32 -e E3_SMALL_ROWS=32)
fi
gpu=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/GB300/ {print $1}')
test -n "$gpu"
v=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers
docker run -d --name "ling33-local-$tag" --network host --ipc host --device "nvidia.com/gpu=$gpu" \
 --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK \
 -v /models/hf/Xylolabs__Ling-3.3-flash-NVFP4:/model:ro \
 -v /models/hf/Ling-3.3-flash-dspark-vllm:/dspark:ro \
 -v "$kit/dspark-k$k.json:/dspark/config.json:ro" \
 -v "$base/configs/config-w4a4.json:/model/config.json:ro" \
 -v "$base/configs/hf_quant_config-w4a4.json:/model/hf_quant_config.json:ro" \
 -v "$base/overlays/modelopt.py:$v/quantization/modelopt.py:ro" \
 -v "$base/overlays/nvfp4.py:$v/fused_moe/oracle/nvfp4.py:ro" \
 -v "$PWD/cache/vllm:/root/.cache/vllm" -v "$PWD/cache/triton:/root/.triton" \
 -v "$PWD/cache/torch:/root/.cache/torch" -v "$PWD/cache/flashinfer:/root/.cache/flashinfer" \
 -e VLLM_NVFP4_TRTLLM_MODULAR=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 \
 -v "$kit:/kit:ro" -v "$kit/$tag:/out" -e PYTHONPATH=/kit -e "SLOTS=${SLOTS:-288}" \
 -e PYTORCH_CUDA_ALLOC_CONF=pinned_max_round_threshold_mb:64 -e "CACHE_MAX=${CACHE_MAX:-24}" -e "EXTRA=${EXTRA:-0}" -e "SMALL_PREFILL=${SMALL_PREFILL:-0}" -e "SPLIT=${SPLIT:-0}" \
 -v "$kit/trt.py:$v/fused_moe/experts/trtllm_nvfp4_moe.py:ro" "${extra[@]}" \
 --entrypoint vllm ling33-vllm:dev872 serve /model --served-model-name ling-3.3-flash \
 --host 127.0.0.1 --port 18137 --tensor-parallel-size 1 --trust-remote-code \
 --offload-backend uva --cpu-offload-gb 253.125 --cpu-offload-params w13_weight w2_weight w13_weight_scale w2_weight_scale \
 --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens "${BATCH:-8192}" --gpu-memory-utilization "${FRAC:-0.965}" \
 --quantization-config '{"moe":{"activation":"nvfp4_per_token"}}' --kernel-config "{\"enable_jit_warmup\":${WARMUP:-true},\"enable_flashinfer_autotune\":false}" \
 --speculative-config "$spec" \
 --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
 --reasoning-parser ling3 --tool-call-parser ling3 --enable-auto-tool-choice
