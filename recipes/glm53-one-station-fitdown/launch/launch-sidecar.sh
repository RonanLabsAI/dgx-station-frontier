#!/usr/bin/env bash
# Copyright 2026 RonanLabs. SPDX-License-Identifier: Apache-2.0
# Route B: start the RTX PRO 6000 warm-expert sidecar for GLM-5.3 (rb/sidecar/peer_server_glm.py) and wait until it
# prints "serving". The warm experts run on FlashInfer 0.7.0's CUTLASS NVFP4 fused MoE (rb/sidecar/fi_cutlass.py)
# with the pinned tactics in rb/fi-tactics.json: fixed-order reductions, bit-repeatable run to run.
# peer_server_glm.py imports b12x at start-up (its other kernel path); b12x master 2cc7f66a must be on PYTHONPATH,
# but it computes nothing on this path. tools/setup.sh clones it.
# Settings are those of the preregistered runs; only paths, defaults and comments differ from the hashed launcher.
# usage: MODEL=<RadixArk/GLM-5.3-NVFP4 dir> [WARM=rowmap-c4000.json] launch-sidecar.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
RB=${RB:-$HERE/rb}; WARM=${WARM:-rowmap-c4000.json}; N=${NAME:-glm53-sidecar}
# The nightly tag (nightly-af7f9488c2210d67e1033ecdc845b087ee7fe92b) is gone from Docker Hub; pull it by digest.
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:3af6a45b060d681aa6254200f87859d1bb3c1f962afb3d15540b4b31d4a41063}
B12X=${B12X:-$HERE/vendor/b12x}; MODEL=${MODEL:?set MODEL to the RadixArk/GLM-5.3-NVFP4 directory}
LOGDIR=${LOGDIR:-$HERE/logs/sidecar-$(date +%m%d-%H%M)}; CACHE=${CACHE:-$HERE/cache/sidecar}
mkdir -p "$LOGDIR" "$CACHE"
RTX=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/RTX PRO 6000/{print $1;exit}')
USED=$(nvidia-smi --id="$RTX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ "${USED:-99999}" -lt 2048 ] || { echo "RTX PRO 6000 busy (${USED} MiB)"; exit 4; }
docker rm -f "$N" 2>/dev/null || true
docker run -d --name "$N" --device "nvidia.com/gpu=$RTX" --ipc host --network host --cap-add SYS_NICE \
  -v "$MODEL":/model:ro -v "$RB":/rb:ro -v "$B12X":/b12x:ro -v "$LOGDIR":/logs -v "$CACHE":/root/.cache \
  -e PYTHONPATH=/b12x -e E3_HOOK_DIR=/rb/patches -e E3_CONFIG=/model/config.json -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e E3_VERIFY=0 -e B12X_DYNAMIC_DETERMINISTIC_OUTPUT=0 -e E3_KERNEL=fi -e E3_FI_TACTICS=/rb/fi-tactics.json \
  --entrypoint bash "$IMAGE" -c "python3 -u /rb/sidecar/peer_server_glm.py --rowmap /rb/$WARM --model /model --ep-rank 0 --ep-size 1 --logdir /logs" >/dev/null
nohup docker logs -f "$N" > "$LOGDIR/sidecar.log" 2>&1 &
echo "LOGDIR=$LOGDIR"
for i in $(seq 1 360); do
  grep -q "^serving" "$LOGDIR/sidecar.log" 2>/dev/null && { echo "serving after $((i*5)) s"; tail -3 "$LOGDIR/sidecar.log"; exit 0; }
  docker ps -q -f "name=^$N$" | grep -q . || { echo "sidecar exited"; tail -30 "$LOGDIR/sidecar.log"; exit 1; }
  sleep 5
done
echo "timeout waiting for serving"; tail -20 "$LOGDIR/sidecar.log"; exit 1
