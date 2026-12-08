#!/usr/bin/env bash
# Copyright 2026 RonanLabs. SPDX-License-Identifier: Apache-2.0
# GLM-5.3 NVFP4 on ONE DGX Station GB300: all routed experts pinned in Grace memory (UVA), a per-layer HBM slot cache
# of hot experts (7,360 slots), GLM-5.3's own MTP layer with 2 draft tokens. This is J-M Recipes' slot-cache recipe
# (MIT, github.com/J-M-Recipes/recipes @ 185c8f5, recipes/dgx-station-gb300/glm-5.3-nvfp4-uva-slot-cache), with:
#   - image: official vllm/vllm-openai:v0.28.0 (tag commit == their 2cf0a691; their image is a local build)
#   - checkpoint: RadixArk/GLM-5.3-NVFP4 @ 6e389189
#   - GPU picked by name (the Station's RTX PRO 6000 is left to the sidecar)
# Same vllm serve flags as the preregistered runs. Only paths, defaults and comments differ from the launcher whose
# sha256 is in the freeze manifest; the serve arguments and container environment are unchanged.
#
# Baseline (GB300 only):   R=<J-M recipe dir> launch-gb300.sh
# Route B (+ RTX PRO 6000): start launch-sidecar.sh first, then
#                          R=<this recipe>/rb WARM=rowmap-c4000.json launch-gb300.sh
# R must contain patches/ and configs/slots-7360-ctx256k.json (tools/setup.sh puts both in place).
# usage: [MODEL=...] [R=...] [WARM=...] [MTP=2] [PORT=8031] [LOGDIR=...] launch-gb300.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
N=${NAME:-glm53-gb300}
IMAGE=${IMAGE:-vllm/vllm-openai:v0.28.0}
MODEL=${MODEL:?set MODEL to the RadixArk/GLM-5.3-NVFP4 directory}; SHARDS=${SHARDS:-47}
R=${R:-$HERE/vendor/jm-recipe}
MTP=${MTP:-2}; SLOTMAP=${SLOTMAP:-slots-7360-ctx256k.json}; SLOTS=${SLOTS:-112}
KV=${KV:-25769803776}; CTX=${CTX:-262144}; SEQS=${SEQS:-1}; SCALAR_FUSE=${SCALAR_FUSE:-1}; PORT=${PORT:-8031}
LOGDIR=${LOGDIR:-$HERE/logs/gb300-$(date +%m%d-%H%M)}; mkdir -p "$LOGDIR/capture"
CACHE=${CACHE:-$HERE/cache/vllm}; mkdir -p "$CACHE"
[ "$(ls "$MODEL"/model-*.safetensors | wc -l)" = "$SHARDS" ] || { echo "weights incomplete: $MODEL"; exit 3; }
[ -f "$R/configs/$SLOTMAP" ] && [ -f "$R/patches/slot_cache_hook.py" ] || { echo "patches or slot map missing under $R"; exit 3; }
GB300=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/GB300/{print $1;exit}')
USED=$(nvidia-smi --id="$GB300" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ "${USED:-99999}" -lt 2048 ] || { echo "GB300 busy (${USED} MiB); the recipe needs < 2 GiB in use"; exit 4; }
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$AVAIL" -ge 430 ] || { echo "MemAvailable ${AVAIL} GiB < 430 (the recipe pins about 420 GiB of Grace memory)"; exit 5; }
ARGS=(/model --host 0.0.0.0 --port "$PORT" --served-model-name glm-5.3 --trust-remote-code
      --quantization modelopt --load-format safetensors
      --offload-backend uva --cpu-offload-gb 420 --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight
      --gpu-memory-utilization 0.95 --kv-cache-dtype bfloat16 --kv-cache-memory "$KV"
      --max-model-len "$CTX" --max-num-seqs "$SEQS" --max-num-batched-tokens 8192
      --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45
      --compilation-config '{"mode":3,"backend":"eager"}')
[ "$MTP" -gt 0 ] && ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
# A cold FlashInfer autotune hangs with the slot-cache hook active, so it is off unless AUTOTUNE=1.
[ "${AUTOTUNE:-0}" = 1 ] || ARGS+=(--kernel-config '{"enable_flashinfer_autotune":false}')
DX=(); PENV=()
# WARM=<rowmap file under $R>: route B. The RTX PRO 6000 sidecar computes those experts (rb/patches/warm_tier.py).
# The sidecar must already be serving; both containers share /dev/shm through --ipc host.
if [ -n "${WARM:-}" ]; then
  [ -f "$R/$WARM" ] || { echo "rowmap missing: $R/$WARM"; exit 3; }
  [ -f /dev/shm/routeb_glm53_peer ] || { echo "no sidecar shared buffer; start launch-sidecar.sh first"; exit 6; }
  DX+=(--ipc host)
  PENV+=(-e E3_VERIFY=0 -e "ROUTEB_WARM=/w/$WARM" -e E3_CONFIG=/model/config.json -e ROUTEB_CHECK=2 -e ROUTEB_TRACE=0
         -e E3_ROUTE_ROWS=0)
fi
docker rm -f "$N" 2>/dev/null || true
docker run -d --name "$N" --device "nvidia.com/gpu=$GB300" --network host --shm-size 32g "${DX[@]}" "${PENV[@]}" \
  -v "$MODEL":/model:ro -v "$CACHE":/root/.cache/vllm -v "$R":/w:ro -v "$LOGDIR/capture":/wcap \
  -v "$R/patches/sitecustomize.py":/usr/lib/python3.12/sitecustomize.py:ro \
  -e VLLM_LOGGING_LEVEL=INFO -e "VLLM_AUTOTUNE_CACHE_KEY=slotcache-S$SLOTS" \
  -e EXACT_PIN=1 -e EXACT_PIN_FILE=/w/patches/exact_pin.py \
  -e "SLOT_CACHE=$SLOTS" -e SLOT_CACHE_HOOK=/w/patches/slot_cache_hook.py -e SLOT_CACHE_CAPTURE=0 \
  -e SLOT_CACHE_ROUTER=ffi -e "SLOT_CACHE_PER_LAYER=/w/configs/$SLOTMAP" -e SLOT_CACHE_UNPACKED=0 \
  -e "SLOT_CACHE_SCALAR_FUSE=$SCALAR_FUSE" -e SLOT_CACHE_LOGIT_RING=0 -e "SLOT_CACHE_STATS_SEC=${STATS_SEC:-20}" \
  -e SLOT_CACHE_BYPASS_TOKENS=16 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  "$IMAGE" "${ARGS[@]}" >/dev/null
nohup docker logs -f "$N" > "$LOGDIR/server.log" 2>&1 &
echo "launched $N (warm=${WARM:-none}); log $LOGDIR/server.log; ready when /v1/models answers on port $PORT"
