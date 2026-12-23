#!/usr/bin/env bash
# Launch GLM-5.4 across 2 DGX Stations (rank 0 on station-left .94, rank 1 on station-right .95)
# using lmsysorg/sglang:glm-5.4 with toggleable optimization knobs for systematic A/B iteration.
#
# Usage: [KNOB=VAL ...] launch_sglang_2station.sh <NODE_RANK: 0|1>
set -euo pipefail

RANK=${1:?usage: launch_sglang_2station.sh <0|1>}
HEAD=${HEAD:-<HEAD_IP>}
DIST_PORT=${DIST_PORT:-29674}
PORT=${PORT:-8004}
NAME=${NAME:-glm54-sglang}
IMAGE=${IMAGE:-lmsysorg/sglang:glm-5.4}
MODEL=${MODEL:-/models/hf/RadixArk__GLM-5.4-NVFP4}
DFLASH_MODEL=${DFLASH_MODEL:-/models/hf/GLM-5.4-DFlash2-sglang}
DFLASH_RAW=${DFLASH_RAW:-/models/hf/Inferact__GLM-5.4-DFlash2}
SERVED_NAME=${SERVED_NAME:-glm-5.4}
LOGFILE=${LOGFILE:-$HOME/glm54/logs/${NAME}-rank${RANK}.log}
mkdir -p "$(dirname "$LOGFILE")" "$HOME/glm54/cache/cute" "$HOME/glm54/cache/tilelang" "$HOME/glm54/cache/proxy" \
  "$HOME/glm54/cache/flashinfer" "$HOME/glm54/cache/triton" "$HOME/glm54/cache/torch" "$HOME/glm54/cache/sglang"

GB300=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/GB300/{print $1;exit}')
[ -n "$GB300" ] || { echo "No GB300 found"; exit 2; }

# Network / Data-Direct / NCCL Tuner
DD=${DD:-1}
HCA=${HCA:-mlx5_0:1,mlx5_1:1}
TUNER_CSV=${TUNER_CSV:-tuner5.csv}
TUNER_LIB=${TUNER_LIB:-libnccl-tuner5.so}
[ -s "$HOME/nccl-tuner/$TUNER_LIB" ] || TUNER_LIB=libnccl-tuner-example.so
DDARGS=()
if [ "$DD" = 1 ]; then
  _C=$(docker create "$IMAGE" true); _T=$(mktemp -d)
  docker cp "$_C:/usr/lib/aarch64-linux-gnu/libibverbs.so.1" "$_T/" >/dev/null
  docker cp "$_C:/usr/lib/aarch64-linux-gnu/libmlx5.so.1" "$_T/" >/dev/null
  docker rm "$_C" >/dev/null
  _IBV=$(readlink "$_T/libibverbs.so.1"); _MLX=$(readlink "$_T/libmlx5.so.1"); rm -rf "$_T"
  [ -c /dev/infiniband/rdma_cm ] && DDARGS+=(--device /dev/infiniband/rdma_cm)
  for dev in /dev/infiniband/uverbs0 /dev/infiniband/uverbs1; do
    [ -c "$dev" ] && DDARGS+=(--device "$dev")
  done
  DDARGS+=(
    -v "$HOME/hostrdma/libibverbs.so.1:/usr/lib/aarch64-linux-gnu/$_IBV:ro"
    -v "$HOME/hostrdma/libmlx5.so.1:/usr/lib/aarch64-linux-gnu/$_MLX:ro"
    -v /usr/lib/aarch64-linux-gnu/libibverbs:/usr/lib/aarch64-linux-gnu/libibverbs:ro
    -v /etc/libibverbs.d:/etc/libibverbs.d:ro
    -e NCCL_IB_QPS_PER_CONNECTION="${NCCL_QPS:-4}"
    -e NCCL_IB_SPLIT_DATA_ON_QPS=1
    -e NCCL_IB_TC=106
  )
  if [ "$TUNER_CSV" != "none" ] && [ -s "$HOME/nccl-tuner/$TUNER_CSV" ]; then
    DDARGS+=(
      -v "$HOME/nccl-tuner:/opt/nccl-tuner:ro"
      -e "NCCL_TUNER_PLUGIN=/opt/nccl-tuner/$TUNER_LIB"
      -e "NCCL_TUNER_CONFIG_FILE=/opt/nccl-tuner/$TUNER_CSV"
    )
  fi
else
  for dev in /dev/infiniband/uverbs0 /dev/infiniband/uverbs1; do
    [ -c "$dev" ] && DDARGS+=(--device "$dev")
  done
fi

# One-Shot RoCE + Fused Add+RMSNorm overlay
ONESHOT=${ONESHOT:-0}
FUSED=${FUSED:-0}
PDL=${PDL:-1}
OSARGS=()
if [ "$ONESHOT" = 1 ]; then
  OV="$HOME/glm54-oneshot-overlay/python/sglang/srt"
  OSARGS+=(
    -v "$OV/distributed/parallel_state.py:/sgl-workspace/sglang/python/sglang/srt/distributed/parallel_state.py:ro"
    -v "$OV/layers/layer_boundary/residual/add_norm.py:/sgl-workspace/sglang/python/sglang/srt/layers/layer_boundary/residual/add_norm.py:ro"
    -v "$OV/layers/layernorm.py:/sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py:ro"
    -v "$OV/managers/scheduler_components/batch_result_processor.py:/sgl-workspace/sglang/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:ro"
    -v "$OV/models/glm5_next.py:/sgl-workspace/sglang/python/sglang/srt/models/glm5_next.py:ro"
    -v "$HOME/r22/station-oneshot:/oneshot:ro"
    -e PYTHONPATH=/oneshot
    -e SGLANG_ONESHOT_ROCE=1
    -e "SGLANG_ONESHOT_FUSED_NORM=$FUSED"
    -e SPARKNET_ROCE_FUSED_NORM_HIDDEN=6144
    -e "SPARKNET_ROCE_PDL=$PDL"
    -e "SGLANG_ONESHOT_FUSED_NORM_MAX_TOKENS=${FN_MAXTOK:-128}"
    -e "SPARKNET_ROCE_BLOCKS=${OS_BLOCKS:-32}"
    -e "SPARKNET_ROCE_HCA=${OS_HCA:-mlx5_1}"
    -e SPARKNET_ROCE_GID_INDEX=3
    -e SPARKNET_ROCE_TRAFFIC_CLASS=106
    -e SPARKNET_ROCE_CACHE_DIR=/gcache/proxy
  )
fi

# Speculative decoding options
SPEC=${SPEC:-none}
SPECARGS=()
case "$SPEC" in
  none) ;;
  mtp1) SPECARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2) ;;
  mtp2) SPECARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3) ;;
  mtp3) SPECARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
  mtp4) SPECARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5) ;;
  dflash2)
    SPECARGS+=(
      --speculative-algorithm DFLASH
      --speculative-draft-model-path /dflash
      --speculative-dflash-block-size "${DFLASH_BLOCK:-8}"
      --speculative-num-draft-tokens "${DFLASH_TOKENS:-8}"
    )
    [ "${DFLASH_BLOCK_VERIFY:-0}" = 1 ] && SPECARGS+=(--speculative-use-block-verification)
    ;;
  *) echo "Unknown SPEC=$SPEC"; exit 2 ;;
esac

# Optional model / kernel args
MODARGS=(
  --model-path /model --trust-remote-code --served-model-name "$SERVED_NAME"
  --dtype bfloat16
  --kv-cache-dtype "${KV_DTYPE:-fp8_e4m3}"
  --tp-size "${TP_SIZE:-2}" --pp-size 1 --ep-size "${EP_SIZE:-2}"
  --moe-a2a-backend "${MOE_A2A:-none}"
  --nnodes 2 --node-rank "$RANK" --dist-init-addr "${HEAD}:${DIST_PORT}"
  --host 0.0.0.0 --port "$PORT"
  --mem-fraction-static "${MEM_FRAC:-0.92}"
  --context-length "${CTX_LEN:-131072}"
  --max-running-requests "${MAX_REQS:-32}"
  --max-prefill-tokens "${MAX_PREFILL:-65536}"
  --chunked-prefill-size "${CHUNK_SIZE:-8192}"
  --cuda-graph-max-bs-decode "${CG_MAX_BS:-32}"
  --disable-prefill-cuda-graph
  --enable-metrics
  --page-size "${PAGE_SIZE:-64}"
  --weight-loader-drop-cache-after-load
  --disable-custom-all-reduce
  --enforce-disable-flashinfer-allreduce-fusion
  --reasoning-parser glm45 --tool-call-parser glm47
)
[ -n "${QUANT:-}" ] && MODARGS+=(--quantization "$QUANT")
[ -n "${MOE_BACKEND:-}" ] && MODARGS+=(--moe-runner-backend "$MOE_BACKEND")
[ -n "${DSA_PREFILL:-}" ] && MODARGS+=(--dsa-prefill-backend "$DSA_PREFILL")
[ -n "${DSA_DECODE:-}" ] && MODARGS+=(--dsa-decode-backend "$DSA_DECODE")
[ "${LANG_ONLY:-0}" = 1 ] && MODARGS+=(--language-model-only)
[ "${DISABLE_SHARED_FUSION:-1}" = 1 ] && MODARGS+=(--disable-shared-experts-fusion)
[ "${FP4_INDEXER:-0}" = 1 ] && MODARGS+=(--enable-dsa-fp4-indexer)

ENVARGS=(
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e NCCL_SOCKET_IFNAME=enP1p3s0f1np1 -e GLOO_SOCKET_IFNAME=enP1p3s0f1np1
  -e "NCCL_IB_HCA==$HCA" -e NCCL_IB_DISABLE=0 -e NCCL_NET_GDR_LEVEL=SYS -e NCCL_DMABUF_ENABLE=1
  -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET
  -e "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=${NVFP4_PER_TOK:-0}"
  -e "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN=${FP8_ATTN:-0}"
  -e "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE=${FP8_NEXTN:-0}"
  -e "SGLANG_GLM_NEXTN_MOE_PTPC=${NEXTN_PTPC:-0}"
  -e "SGLANG_NVFP4_ONLINE_DENSE_LINEAR=${ONLINE_DENSE:-0}"
  -e "SGLANG_ENABLE_GLM_LOOP_FUSED_FP8_DECODE=${LOOP_FUSED_FP8:-1}"
  -e "SGLANG_ENABLE_GLM_LOOP_FUSED_H64_DECODE=${LOOP_FUSED_H64:-1}"
  -e "SGLANG_ENABLE_GLM_LOOP_DECODE_PREP=${LOOP_DECODE_PREP:-1}"
  -e CUTE_DSL_CACHE_DIR=/gcache/cute -e TILELANG_CACHE_DIR=/gcache/tilelang
)
[ -n "${LOOP_FUSED_FP4:-}" ] && ENVARGS+=(-e "SGLANG_ENABLE_GLM_LOOP_FUSED_FP4_DECODE=$LOOP_FUSED_FP4")
[ -n "${LOOP_COMPACT_KV:-}" ] && ENVARGS+=(-e "SGLANG_ENABLE_GLM_LOOP_COMPACT_KV_DECODE=$LOOP_COMPACT_KV")

MOUNTS=(
  -v "$MODEL":/model:ro
  -v "$HOME/glm54/cache":/gcache
  -v "$HOME/glm54/cache/flashinfer":/root/.cache/flashinfer
  -v "$HOME/glm54/cache/triton":/root/.triton
  -v "$HOME/glm54/cache/torch":/root/.cache/torch
  -v "$HOME/glm54/cache/sglang":/root/.cache/sglang
  -v "$HOME/glm54/kit":/kit:ro
  -v "$HOME/glm54/configs":/gcfg:ro
)
[ -d "$DFLASH_MODEL" ] && MOUNTS+=(-v "$DFLASH_MODEL":/dflash:ro)
[ -d "$DFLASH_RAW" ] && MOUNTS+=(-v "$DFLASH_RAW":"$DFLASH_RAW":ro)

# Optional local RTX PRO 6000 parallel-expert sidecar (2x GB300 + 2x RTX PRO 6000)
if [ -n "${SIDECAR_ROWMAP:-}" ]; then
  ENVARGS+=(
    -e "SGLANG_ROUTEB_WARM=/gcfg/$SIDECAR_ROWMAP"
    -e "SGLANG_ROUTEB_MIN_T=${SIDECAR_MIN_T:-1}"
    -e "SGLANG_ROUTEB_MAX_T=${SIDECAR_MAX_T:-64}"
    -e "SGLANG_ROUTEB_CHECK=${SIDECAR_CHECK:-2}"
    -e E3_CONFIG=/model/config.json
    -e "E3_SHM=${E3_SHM:-/dev/shm/routeb_glm54_peer}"
  )
fi

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --name "$NAME" --network host --ipc host \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  --cap-add IPC_LOCK --cap-add SYS_NICE \
  --device "nvidia.com/gpu=$GB300" \
  "${DDARGS[@]}" "${OSARGS[@]}" "${MOUNTS[@]}" "${ENVARGS[@]}" \
  --entrypoint python3 "$IMAGE" -m sglang.launch_server \
  "${MODARGS[@]}" "${SPECARGS[@]}" ${EXTRA_ARGS:-} >/dev/null

nohup docker logs -f "$NAME" > "$LOGFILE" 2>&1 < /dev/null &
echo "launched $NAME rank=$RANK host=$(hostname) gpu=$GB300 dd=$DD hca=$HCA oneshot=$ONESHOT fused=$FUSED spec=$SPEC log=$LOGFILE"
