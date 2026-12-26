#!/usr/bin/env bash
# Verified Max-Out Champion Launcher for Ling-3.3-flash-NVFP4 on 2x DGX Station (GB300).
# Usage:
#   ~/ling33/launch/launch_champion.sh 0   # on rank-0 Station (HEAD_IP, e.g. 192.168.101.1)
#   ~/ling33/launch/launch_champion.sh 1   # on rank-1 Station (WORKER_IP, e.g. 192.168.101.2)
#
# Profiles (default: PROFILE=serving):
#   PROFILE=serving  -> m10-w4a4-autotune-fixed (W4A4 TRTLLM-Mod + 147-boundary Fused-Norm OneShot + 44/44 FlashInfer autotune, k=4):
#       C1 161.6/236.0/256.7 | C4 402.7 | C8 666.4 | C16 904.2 | C32 1,441.8 | Prefill 12.5K/12.9K | 125K needle 12.4K PASS | 15/16 (16/16 thinking)
#   PROFILE=c16      -> m07-w4a4-fused-fidraft (untuned heuristics, slightly higher C16=965.9, C1=247.7/269.6):
#       C1 160.7/247.7/269.6 | C8 668.7 | C16 965.9 | C32 1,387.9 | 15/16
#   PROFILE=w4a16    -> os02-k4-b32 fallback (pure W4A16 Marlin, no W4A4 activation quant):
#       C1 146.0/210.0/227.8 | C8 557.8 | C32 1,052.3 | 15/16
set -euo pipefail
RANK=${1:?usage: launch_champion.sh <0|1>}
PROFILE=${PROFILE:-serving}

case "$PROFILE" in
  serving)
    exec env \
      NAME="${NAME:-ling33-champion}" \
      W4A4_PERTOK=1 W4A4_HYBRID=1 TRTLLM_MODULAR=1 FI_BUCKETS=1 \
      ONESHOT=1 OS_BLOCKS="${OS_BLOCKS:-32}" OS_FUSED_NORM=1 \
      ROCE_TUNE=1 USE_TUNER5=1 COMP_MODE=3 MAX_REQS="${MAX_REQS:-32}" MEM_FRAC="${MEM_FRAC:-0.95}" \
      MOE_BACKEND=auto \
      DSPARK_TOKENS=4 DSPARK_CFG_OVERLAY="$HOME/ling33/dspark-k4.json" DSPARK_MOE=auto \
      "$HOME/ling33/launch/launch_vllm_opt.sh" "$RANK"
    ;;
  c16)
    exec env \
      NAME="${NAME:-ling33-champion}" \
      W4A4_PERTOK=1 W4A4_HYBRID=1 TRTLLM_MODULAR=1 FI_BUCKETS=0 \
      ONESHOT=1 OS_BLOCKS="${OS_BLOCKS:-32}" OS_FUSED_NORM=1 \
      ROCE_TUNE=1 USE_TUNER5=1 COMP_MODE=3 MAX_REQS="${MAX_REQS:-32}" MEM_FRAC="${MEM_FRAC:-unset}" \
      MOE_BACKEND=auto \
      DSPARK_TOKENS=4 DSPARK_CFG_OVERLAY="$HOME/ling33/dspark-k4.json" DSPARK_MOE=auto \
      EXTRA_ARGS="--disable-flashinfer-autotune" \
      "$HOME/ling33/launch/launch_vllm_opt.sh" "$RANK"
    ;;
  w4a16)
    exec env \
      NAME="${NAME:-ling33-champion}" \
      W4A4_PERTOK=0 W4A4_HYBRID=0 FI_BUCKETS=0 \
      ONESHOT=1 OS_BLOCKS="${OS_BLOCKS:-32}" OS_FUSED_NORM=0 \
      ROCE_TUNE=1 USE_TUNER5=1 COMP_MODE=3 MAX_REQS="${MAX_REQS:-32}" MEM_FRAC="${MEM_FRAC:-unset}" \
      MOE_BACKEND=auto \
      DSPARK_TOKENS=4 DSPARK_CFG_OVERLAY="$HOME/ling33/dspark-k4.json" DSPARK_MOE=triton \
      "$HOME/ling33/launch/launch_vllm_opt.sh" "$RANK"
    ;;
  *)
    echo "Unknown PROFILE=$PROFILE (expected serving|c16|w4a16)" >&2
    exit 2
    ;;
esac
