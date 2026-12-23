#!/usr/bin/env bash
# Launch RTX PRO 6000 warm-expert / parallel-expert sidecar for GLM-5.4 NVFP4.
# Uses FlashInfer CUTLASS NVFP4 (fi_cutlass.py) inside lmsysorg/sglang:glm-5.4 or vllm/vllm-openai:glm54.
#
# Usage: ROWMAP=/path/to/rowmap.json [EP_RANK=0 EP_SIZE=1] launch_sidecar.sh
set -euo pipefail

ROWMAP=${ROWMAP:?set ROWMAP to rowmap JSON path}
MODEL=${MODEL:-/models/hf/RadixArk__GLM-5.4-NVFP4}
KIT=${KIT:-$HOME/glm54/kit}
IMAGE=${IMAGE:-lmsysorg/sglang:glm-5.4}
NAME=${NAME:-glm54-sidecar}
EP_RANK=${EP_RANK:-0}
EP_SIZE=${EP_SIZE:-1}
SHM=${E3_SHM:-/dev/shm/routeb_glm54_peer}
LOGFILE=${LOGFILE:-$HOME/glm54/logs/${NAME}.log}
mkdir -p "$(dirname "$LOGFILE")" "$HOME/glm54/cache/sidecar"

RTX=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/RTX PRO 6000/{print $1;exit}')
[ -n "$RTX" ] || { echo "No RTX PRO 6000 found"; exit 2; }

docker rm -f "$NAME" 2>/dev/null || true
rm -f "$SHM" 2>/dev/null || true

docker run -d --name "$NAME" \
  --device "nvidia.com/gpu=$RTX" --ipc host --network host --cap-add SYS_NICE \
  -v "$MODEL":/model:ro -v "$KIT":/rb:ro -v "$(dirname "$ROWMAP")":/rm:ro \
  -v "$HOME/glm54/cache/sidecar":/root/.cache \
  -e E3_HOOK_DIR=/rb/patches -e E3_CONFIG=/model/config.json \
  -e E3_SHM="$SHM" -e E3_KERNEL="${E3_KERNEL:-fi}" \
  -e E3_FI_TACTICS="${E3_FI_TACTICS:-/rb/fi-tactics.json}" \
  -e E3_FI_FUSED_FINALIZE="${E3_FI_FUSED_FINALIZE:-0}" \
  -e E3_VERIFY=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --entrypoint python3 "$IMAGE" \
  -u /rb/sidecar/peer_server_glm.py \
  --rowmap "/rm/$(basename "$ROWMAP")" --model /model \
  --ep-rank "$EP_RANK" --ep-size "$EP_SIZE" --logdir /tmp >/dev/null

nohup docker logs -f "$NAME" > "$LOGFILE" 2>&1 < /dev/null &
echo "launched $NAME on RTX=$RTX rowmap=$ROWMAP ep=${EP_RANK}/${EP_SIZE} log=$LOGFILE"
for i in $(seq 1 180); do
  if grep -q "^serving" "$LOGFILE" 2>/dev/null; then
    echo "sidecar READY after $((i*2))s:"
    tail -n 3 "$LOGFILE"
    exit 0
  fi
  if ! docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true; then
    echo "sidecar EXITED:"
    tail -n 30 "$LOGFILE"
    exit 1
  fi
  sleep 2
done
echo "sidecar timeout"; tail -n 20 "$LOGFILE"; exit 1
