#!/usr/bin/env bash
# Parameterized Ling-3.3-flash-NVFP4 vLLM dev872 2-Station launcher (OneShot RoCE + W4A4 per-token + FlashInfer buckets).
set -euo pipefail

RANK=${1:?usage: launch_vllm_opt.sh <0|1>}
HEAD=${HEAD:-192.168.101.1}
MASTER_PORT=${MASTER_PORT:-29685}
PORT=${PORT:-8007}
NAME=${NAME:-ling33-opt}
IMAGE=${IMAGE:-ling33-vllm:dev872}
MODEL=${MODEL:-/models/hf/Xylolabs__Ling-3.3-flash-NVFP4}
DSPARK_DIR=${DSPARK_DIR:-/models/hf/Ling-3.3-flash-dspark-vllm}
SERVED_NAME=${SERVED_NAME:-ling-3.3-flash}
HCA=${HCA:-mlx5_1:1}
LOGFILE=${LOGFILE:-$HOME/ling33/logs/${NAME}-rank${RANK}.log}
mkdir -p "$(dirname "$LOGFILE")" "$HOME/ling33/cache/"{vllm,triton,torch,flashinfer,proxy}

GB300=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F", " '/GB300/{print $1;exit}')
[ -n "$GB300" ] || { echo "No GB300 found"; exit 2; }
[ "${DROP_CACHE:-0}" = 1 ] && { sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true; }

DEVARGS=(--device "nvidia.com/gpu=$GB300")
for dev in /dev/infiniband/uverbs0 /dev/infiniband/uverbs1 /dev/infiniband/rdma_cm; do
  [ -c "$dev" ] && DEVARGS+=(--device "$dev")
done

VOLARGS=(
  -v "$MODEL":/model:ro
  -v "$HOME/ling33/cache/vllm":/root/.cache/vllm
  -v "$HOME/ling33/cache/triton":/root/.triton
  -v "$HOME/ling33/cache/torch":/root/.cache/torch
  -v "$HOME/ling33/cache/flashinfer":/root/.cache/flashinfer
)

# W4A4 dynamic per-token NVFP4 overlay (uses Blackwell SM103 FP4xFP4 tensor cores)
QUANT_ARGS=()
if [ "${W4A4_PERTOK:-0}" = 1 ]; then
  VOLARGS+=(
    -v "$HOME/ling33/overlay/config-w4a4.json:/model/config.json:ro"
    -v "$HOME/ling33/overlay/hf_quant_config-w4a4.json:/model/hf_quant_config.json:ro"
  )
  QUANT_ARGS+=(--quantization-config '{"moe":{"activation":"nvfp4_per_token"}}')
fi
if [ "${W4A4_HYBRID:-0}" = 1 ]; then
  VOLARGS+=(
    -v "$HOME/ling33/overlay/modelopt.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/modelopt.py:ro"
    -v "$HOME/ling33/overlay/nvfp4.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:ro"
  )
fi


# Expanded FlashInfer autotune buckets (eliminates tactic=-1 cliff at 60/120/160 draft tokens)
if [ "${FI_BUCKETS:-0}" = 1 ]; then
  VOLARGS+=(
    -v "$HOME/ling33/overlay/kernel_warmup.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/warmup/kernel_warmup.py:ro"
    -v "$HOME/ling33/overlay/autotuner.py:/usr/local/lib/python3.14/dist-packages/flashinfer/autotuner/autotuner.py:ro"
  )
fi

NCCL_ENV=(
  -e NCCL_SOCKET_IFNAME=enP1p3s0f1np1 -e GLOO_SOCKET_IFNAME=enP1p3s0f1np1
  -e "NCCL_IB_HCA==$HCA" -e NCCL_IB_DISABLE=0 -e NCCL_NET_GDR_LEVEL=SYS -e NCCL_DMABUF_ENABLE=1
  -e NCCL_DEBUG=WARN
)
if [ "${ROCE_TUNE:-0}" = 1 ]; then
  NCCL_ENV+=(
    -e "NCCL_IB_QPS_PER_CONNECTION=${NCCL_QPS:-4}"
    -e "NCCL_IB_SPLIT_DATA_ON_QPS=${NCCL_SPLIT_QPS:-1}"
    -e "NCCL_IB_TC=${NCCL_TC:-106}"
  )
fi
if [ "${USE_TUNER5:-0}" = 1 ] && [ -s "$HOME/nccl-tuner/libnccl-tuner5.so" ]; then
  VOLARGS+=(-v "$HOME/nccl-tuner:/opt/nccl-tuner:ro")
  NCCL_ENV+=(
    -e NCCL_TUNER_PLUGIN=/opt/nccl-tuner/libnccl-tuner5.so
    -e "NCCL_TUNER_CONFIG_FILE=/opt/nccl-tuner/${TUNER_CSV:-tuner5.csv}"
  )
fi

# OneShot RoCE collectives (sparknet.oneshot)
OSARGS=()
if [ "${ONESHOT:-0}" = 1 ]; then
  OS_DIR="${ONESHOT_DIR:-$( [ "${OS_FUSED_NORM:-0}" = 1 ] && echo "$HOME/n3dsw1/station-oneshot" || echo "$HOME/r22/station-oneshot" )}"
  VOLARGS+=(
    -v "$HOME/ling33/overlay/cuda_communicator.py:/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/cuda_communicator.py:ro"
    -v "$OS_DIR:/oneshot:ro"
    -v "$HOME/ling33/cache/proxy:/ling33proxy"
  )
  OSARGS+=(
    -e PYTHONPATH=/oneshot
    -e VLLM_ONESHOT_ROCE=1
    -e SPARKNET_ROCE_ALLOW_C2C=1
    -e "SPARKNET_ROCE_HCA=${OS_HCA:-mlx5_1}"
    -e "SPARKNET_ROCE_GID_INDEX=${OS_GID:-3}"
    -e "SPARKNET_ROCE_TRAFFIC_CLASS=${OS_TC:-106}"
    -e "SPARKNET_ROCE_BLOCKS=${OS_BLOCKS:-32}"
    -e "SPARKNET_ROCE_PDL=${OS_PDL:-1}"
    -e SPARKNET_ROCE_CACHE_DIR=/ling33proxy
  )
  if [ "${OS_FUSED_NORM:-0}" = 1 ]; then
    VOLARGS+=(
      -v "$HOME/ling33/overlay/bailing_v3_model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/bailing_v3/common/model.py:ro"
      -v "$HOME/ling33/overlay/dspark_mla.py:/usr/local/lib/python3.14/dist-packages/vllm/models/bailing_v3/common/dspark_mla.py:ro"
    )
    OSARGS+=(
      -e SPARKNET_ROCE_FUSED_NORM=1
      -e "SPARKNET_ROCE_FUSED_NORM_HIDDEN=${OS_FUSED_HIDDEN:-4096}"
      -e "SPARKNET_ROCE_NORM_ORDER=${OS_NORM_ORDER:-cuda}"
    )
  fi
fi

SPEC=${SPEC:-dspark}
SPECARGS=()
if [ "$SPEC" = dspark ]; then
  VOLARGS+=(-v "$DSPARK_DIR":/dspark:ro)
  [ -n "${DSPARK_CFG_OVERLAY:-}" ] && [ -f "$DSPARK_CFG_OVERLAY" ] && VOLARGS+=(-v "$DSPARK_CFG_OVERLAY":/dspark/config.json:ro)
  SPEC_JSON=$(python3 -c '
import json, os
cfg = {
    "method": "dspark",
    "model": "/dspark",
    "num_speculative_tokens": int(os.environ.get("DSPARK_TOKENS", "5")),
    "attention_backend": os.environ.get("DSPARK_ATTN", "TRITON_MLA"),
}
moe = os.environ.get("DSPARK_MOE", "triton")
if moe != "auto":
    cfg["moe_backend"] = moe
if os.environ.get("DRAFT_TP"):
    cfg["draft_tensor_parallel_size"] = int(os.environ["DRAFT_TP"])
print(json.dumps(cfg))
')
  SPECARGS+=(--speculative-config "$SPEC_JSON")
fi

COMP_JSON=$(python3 -c '
import json, os
cfg = {
    "mode": int(os.environ.get("COMP_MODE", "0")),
    "cudagraph_mode": os.environ.get("CUDAGRAPH_MODE", "FULL_DECODE_ONLY"),
}
if os.environ.get("CG_MAX_SIZE"):
    cfg["max_cudagraph_capture_size"] = int(os.environ["CG_MAX_SIZE"])

print(json.dumps(cfg))
')

EXTRA_RANK_ARGS=()
[ "$RANK" != "0" ] && EXTRA_RANK_ARGS+=(--headless)

VLLM_ARGS=(
  serve /model
  --served-model-name "$SERVED_NAME"
  --host 0.0.0.0 --port "$PORT"
  --distributed-executor-backend mp
  --nnodes 2 --node-rank "$RANK"
  --master-addr "$HEAD" --master-port "$MASTER_PORT"
  --tensor-parallel-size 2
  --max-model-len "${CTX_LEN:-131072}"
  --max-num-seqs "${MAX_REQS:-32}"
  --compilation-config "$COMP_JSON"
  --reasoning-parser ling3 --tool-call-parser ling3
  --enable-auto-tool-choice --trust-remote-code
  "${QUANT_ARGS[@]}"
  "${EXTRA_RANK_ARGS[@]}"
  "${SPECARGS[@]}"
)
[ "${MOE_BACKEND:-marlin}" != "auto" ] && VLLM_ARGS+=(--moe-backend "${MOE_BACKEND:-marlin}")
[ "${MEM_FRAC:-0.92}" != "unset" ] && VLLM_ARGS+=(--gpu-memory-utilization "${MEM_FRAC:-0.92}")
[ "${ENABLE_EP:-0}" = 1 ] && VLLM_ARGS+=(--enable-expert-parallel)
[ "${PREFIX_CACHE:-1}" = 1 ] && VLLM_ARGS+=(--enable-prefix-caching)

MY_IP=$( [ "$RANK" = "0" ] && echo "$HEAD" || echo "${WORKER_IP:-192.168.101.2}" )
APP_ENV=(
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e VLLM_HOST_IP="$MY_IP"
)
if [ "${TRTLLM_MODULAR:-0}" = 1 ]; then
  APP_ENV+=(-e VLLM_NVFP4_TRTLLM_MODULAR=1)
fi

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --name "$NAME" --network host --ipc host \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK --cap-add SYS_NICE \
  "${DEVARGS[@]}" "${VOLARGS[@]}" "${NCCL_ENV[@]}" "${OSARGS[@]}" "${APP_ENV[@]}" \
  --entrypoint vllm "$IMAGE" "${VLLM_ARGS[@]}" ${EXTRA_ARGS:-} >/dev/null

nohup docker logs -f "$NAME" > "$LOGFILE" 2>&1 < /dev/null &
echo "launched $NAME rank=$RANK w4a4=${W4A4_PERTOK:-0} fibuckets=${FI_BUCKETS:-0} oneshot=${ONESHOT:-0} blocks=${OS_BLOCKS:-32} spec=${SPEC_JSON:-none}"
