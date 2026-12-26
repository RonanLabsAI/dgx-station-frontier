#!/usr/bin/env bash
# Coordinate one optimization cycle across rank-0 (this host) + rank-1 (${WORKER_SSH}).
# Usage: WORKER_SSH=user@192.168.101.2 run_cycle.sh <TAG> <BENCH_MODE: quick|full> <CONCS> <ENV_ASSIGNMENTS...>
set -euo pipefail
TAG=${1:?tag}; shift
BMODE=${1:?quick|full}; shift
CONCS=${1:?concs}; shift
ENVS="$*"
WORKER_SSH=${WORKER_SSH:-192.168.101.2}

NAME="ling33-opt"
echo "========== CYCLE $TAG ($ENVS) =========="
T0=$(date +%s)

# Stop any prior container cleanly on both nodes
docker rm -f "$NAME" 2>/dev/null || true
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_SSH" "docker rm -f $NAME 2>/dev/null || true"

# Launch rank 0 and rank 1
env NAME="$NAME" $ENVS ~/ling33/launch/launch_vllm_opt.sh 0
ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_SSH" "env NAME=$NAME $ENVS ~/ling33/launch/launch_vllm_opt.sh 1"

# Wait for ready or early exit
READY=0
for i in $(seq 1 260); do
  if curl -sf -m 2 http://127.0.0.1:8007/v1/models >/dev/null 2>&1; then
    READY=1
    break
  fi
  st=$(docker inspect -f "{{.State.Status}}" "$NAME" 2>/dev/null || echo missing)
  st1=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$WORKER_SSH" "docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null || echo missing")
  if [ "$st" != "running" ] || [ "$st1" != "running" ]; then
    echo "FAILED ($TAG): rank0=$st rank1=$st1 after $((i*3))s"
    echo "--- rank0 tail ---"; tail -n 35 ~/ling33/logs/${NAME}-rank0.log 2>/dev/null || true
    echo "--- rank1 tail ---"; ssh -o BatchMode=yes "$WORKER_SSH" "tail -n 35 ~/ling33/logs/${NAME}-rank1.log 2>/dev/null || true"
    docker rm -f "$NAME" 2>/dev/null || true
    ssh -o BatchMode=yes "$WORKER_SSH" "docker rm -f $NAME 2>/dev/null || true"
    exit 1
  fi
  sleep 3
done
if [ "$READY" != 1 ]; then
  echo "TIMEOUT ($TAG)"
  tail -n 35 ~/ling33/logs/${NAME}-rank0.log 2>/dev/null || true
  docker rm -f "$NAME" 2>/dev/null || true
  ssh -o BatchMode=yes "$WORKER_SSH" "docker rm -f $NAME 2>/dev/null || true"
  exit 2
fi
BOOT_S=$(( $(date +%s) - T0 ))
MEM=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader | awk -F", " '/GB300/{print $2}')
echo "[$TAG] READY in ${BOOT_S}s | GB300 mem: $MEM"

# Benchmark
python3 ~/ling33/bench.py \
  --base-url http://127.0.0.1:8007/v1 \
  --model ling-3.3-flash \
  --tag "$TAG" \
  --mode "$BMODE" \
  --concs "$CONCS" \
  --out "$HOME/ling33/runs/${TAG}-bench.json"

# Quality check
if [ "${SKIP_QUALITY:-0}" != 1 ]; then
  QFLAG=""
  [ "${CORE_ONLY:-1}" = 1 ] && QFLAG="--core-only"
  python3 ~/ling33/quality_check.py \
    --base-url http://127.0.0.1:8007/v1 \
    --model ling-3.3-flash \
    --tag "$TAG" \
    $QFLAG \
    --out "$HOME/ling33/runs/${TAG}-quality.json"
fi

# Clean teardown unless KEEP_UP=1
if [ "${KEEP_UP:-0}" != 1 ]; then
  docker rm -f "$NAME" 2>/dev/null || true
  ssh -o BatchMode=yes "$WORKER_SSH" "docker rm -f $NAME 2>/dev/null || true"
fi
echo "========== CYCLE $TAG DONE =========="
