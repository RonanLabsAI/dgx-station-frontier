#!/usr/bin/env bash
# Launch GLM-5.4 NVFP4 on 1x GB300 (optionally + RTX PRO 6000 warm-expert sidecar) using vllm/vllm-openai:glm54.
#
# Usage: [SLOTS=112 SLOTMAP=... NATIVE_LAYERS=26-53 WARM=... SPEC=none|mtp2|dflash2 ...] launch_vllm_1station.sh
set -euo pipefail

NAME=${NAME:-glm54-vllm}
IMAGE=${IMAGE:-vllm/vllm-openai:glm54}
MODEL=${MODEL:-/models/hf/RadixArk__GLM-5.4-NVFP4}
DFLASH_MODEL=${DFLASH_MODEL:-/models/hf/Inferact__GLM-5.4-DFlash2}
KIT=${KIT:-$HOME/glm54/kit}
CFGDIR=${CFGDIR:-$HOME/glm54/configs}
PORT=${PORT:-8031}
SERVED_NAME=${SERVED_NAME:-glm-5.4}
LOGFILE=${LOGFILE:-$HOME/glm54/logs/${NAME}.log}
CAPDIR=${CAPDIR:-$HOME/glm54/capture/${NAME}}
mkdir -p "$(dirname "$LOGFILE")" "$CAPDIR" "$HOME/glm54/cache/vllm" "$HOME/glm54/cache/vllm-fi" "$HOME/glm54/cache/vllm-triton" "$HOME/glm54/cache/vllm-torch" "$CFGDIR"

GB300=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/GB300/{print $1;exit}')
[ -n "$GB300" ] || { echo "No GB300 found"; exit 2; }

# Drop page cache so Grace RAM has maximum contiguous headroom
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true

SLOTS=${SLOTS:-96}
SLOTMAP=${SLOTMAP:-}
NATIVE_LAYERS=${NATIVE_LAYERS:-}
CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-420}
KV_DTYPE=${KV_DTYPE:-nvfp4_ds_mla}
KV_MEM=${KV_MEM:-17179869184}
CTX=${CTX:-131072}
SEQS=${SEQS:-16}
SCALAR_FUSE=${SCALAR_FUSE:-1}
SPEC=${SPEC:-none}
WARM=${WARM:-}
BYPASS_TOKENS=${BYPASS_TOKENS:-16}
ROUTER=${ROUTER:-ffi}
QUANT=${QUANT:-}
LANG_ONLY=${LANG_ONLY:-1}
RUST_FE=${RUST_FE:-1}
COPY_BLOCK=${COPY_BLOCK:-2048}

ARGS=(
  /model --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" --trust-remote-code
  --load-format safetensors
  --offload-backend uva --cpu-offload-gb "$CPU_OFFLOAD_GB"
  --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight
  --gpu-memory-utilization "${GPU_UTIL:-0.95}"
  --attention-backend "${ATTN_BACKEND:-FLASHINFER_MLA_SPARSE}"
  --kv-cache-dtype "$KV_DTYPE"
  --max-model-len "$CTX" --max-num-seqs "$SEQS" --max-num-batched-tokens "${MAX_BATCH:-8192}"
  --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47
)
[ -n "$QUANT" ] && ARGS+=(--quantization "$QUANT")
[ -n "$KV_MEM" ] && [ "$KV_MEM" != "auto" ] && ARGS+=(--kv-cache-memory "$KV_MEM")
[ "$LANG_ONLY" = 1 ] && ARGS+=(--language-model-only)
[ -n "${COMPILATION_CFG:-}" ] && ARGS+=(--compilation-config "$COMPILATION_CFG")

KCFG=${KERNEL_CFG:-'{"enable_flashinfer_autotune":false,"sparse_indexer_topk_backend":"flashinfer_gvr2"}'}
[ -n "$KCFG" ] && ARGS+=(--kernel-config "$KCFG")

case "$SPEC" in
  none) ;;
  mtp1) ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}') ;;
  mtp2) ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":2}') ;;
  mtp3) ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}') ;;
  dflash2)
    ARGS+=(--speculative-config '{"method":"dflash","model":"/dflash","num_speculative_tokens":'"${DFLASH_TOKENS:-7}"',"attention_backend":"FLASH_ATTN","kv_cache_dtype":"auto","draft_sample_method":"'"${DFLASH_SAMPLE:-greedy}"'","rejection_sample_method":"'"${DFLASH_REJECT:-block}"'"}')
    ;;
  *) echo "Unknown SPEC=$SPEC"; exit 2 ;;
esac

ENVS=(
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e VLLM_LOGGING_LEVEL=INFO
  -e "VLLM_USE_RUST_FRONTEND=$RUST_FE"
  -e "VLLM_AUTOTUNE_CACHE_KEY=glm54-S${SLOTS}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e EXACT_PIN=1 -e EXACT_PIN_FILE=/w/patches/exact_pin.py
)
MOUNTS=(
  -v "$MODEL":/model:ro
  -v "$HOME/glm54/cache/vllm":/root/.cache/vllm
  -v "$HOME/glm54/cache/vllm-fi":/root/.cache/flashinfer
  -v "$HOME/glm54/cache/vllm-triton":/root/.triton
  -v "$HOME/glm54/cache/vllm-torch":/root/.cache/torch
  -v "$KIT":/w:ro
  -v "$CFGDIR":/wcfg:ro
  -v "$CAPDIR":/wcap
  -v "$KIT/patches/sitecustomize.py":/usr/lib/python3.14/sitecustomize.py:ro
)
[ -d "$DFLASH_MODEL" ] && MOUNTS+=(-v "$DFLASH_MODEL":/dflash:ro)

if [ "$SLOTS" -gt 0 ]; then
  ENVS+=(
    -e "SLOT_CACHE=$SLOTS"
    -e SLOT_CACHE_HOOK=/w/patches/slot_cache_hook.py
    -e SLOT_CACHE_CAPTURE=0
    -e "SLOT_CACHE_ROUTER=$ROUTER"
    -e "SLOT_CACHE_SCALAR_FUSE=$SCALAR_FUSE"
    -e SLOT_CACHE_LOGIT_RING=0
    -e "SLOT_CACHE_STATS_SEC=${STATS_SEC:-20}"
    -e "SLOT_CACHE_BYPASS_TOKENS=$BYPASS_TOKENS"
    -e "SLOT_CACHE_SCALES_TO_HOST=${SCALES_TO_HOST:-1}"
    -e "SLOT_CACHE_COPY_BLOCK=$COPY_BLOCK"
    -e "SLOT_CACHE_FUSE_COPY=${FUSE_COPY:-0}"
    -e "SLOT_CACHE_MAX_ROUTES_MULT=${MAX_ROUTES_MULT:-1.0}"
  )
  [ -n "$SLOTMAP" ] && ENVS+=(-e "SLOT_CACHE_PER_LAYER=/wcfg/$SLOTMAP")
  [ -n "$NATIVE_LAYERS" ] && ENVS+=(-e "SLOT_CACHE_NATIVE_LAYERS=$NATIVE_LAYERS")
fi

DX=()
if [ -n "$WARM" ]; then
  [ -f "$CFGDIR/$WARM" ] || { echo "rowmap missing: $CFGDIR/$WARM"; exit 3; }
  [ -f "${E3_SHM:-/dev/shm/routeb_glm54_peer}" ] || { echo "sidecar shm missing; start launch_sidecar.sh first"; exit 6; }
  DX+=(--ipc host)
  ENVS+=(
    -e "ROUTEB_WARM=/wcfg/$WARM"
    -e E3_CONFIG=/model/config.json
    -e "E3_SHM=${E3_SHM:-/dev/shm/routeb_glm54_peer}"
    -e "ROUTEB_MAX_T=${ROUTEB_MAX_T:-$BYPASS_TOKENS}"
    -e "ROUTEB_CHECK=${ROUTEB_CHECK:-2}"
    -e ROUTEB_TRACE=0 -e E3_VERIFY=0 -e E3_ROUTE_ROWS=0
  )
fi

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --name "$NAME" --device "nvidia.com/gpu=$GB300" --network host --shm-size 32g \
  "${DX[@]}" "${MOUNTS[@]}" "${ENVS[@]}" \
  "$IMAGE" "${ARGS[@]}" ${EXTRA_ARGS:-} >/dev/null

nohup docker logs -f "$NAME" > "$LOGFILE" 2>&1 < /dev/null &
echo "launched $NAME gpu=$GB300 slots=$SLOTS native=${NATIVE_LAYERS:-none} warm=${WARM:-none} spec=$SPEC log=$LOGFILE"
