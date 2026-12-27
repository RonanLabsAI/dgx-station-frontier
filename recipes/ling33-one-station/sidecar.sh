#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/RTX PRO 6000/ {print $1}')
test -n "$gpu"
mkdir -p sidecache peer
docker run -d --name ling33-local-sidecar --device "nvidia.com/gpu=$gpu" --ipc host --network none \
 --ulimit memlock=-1:-1 --cap-add IPC_LOCK \
 -v /models/hf/Xylolabs__Ling-3.3-flash-NVFP4:/model:ro -v "$PWD:/kit:ro" \
 -v "$PWD/sidecache:/root/.cache" -v "$PWD/peer:/logs" \
 -e E3_HOOK_DIR=/kit -e E3_CONFIG=/model/config.json -e E3_SHM=/dev/shm/ling33-local \
 -e E3_MAX_ROWS=32 -e E3_SMALL_ROWS=32 -e E3_KERNEL=b12x -e OMP_NUM_THREADS=6 \
 -e "LING_SCALE=${LING_SCALE:-128}" --entrypoint python3 ling33-vllm:dev872 \
 -u /kit/server.py --rowmap "/kit/warm.json" --model /model --ep-rank 0 --ep-size 1 --logdir /logs
