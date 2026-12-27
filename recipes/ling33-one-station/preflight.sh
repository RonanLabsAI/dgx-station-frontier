#!/usr/bin/env bash
# Run on an idle Station. Read only.
set -euo pipefail
cd "$(dirname "$0")"
profile=${1:?profile required}
case "$profile" in
  gb3|gb4|gb5|pair) ;;
  *) exit 2 ;;
esac
sha256sum -c overlays.sha256
if [[ $profile == pair ]]; then
    width=${WIDTH:-96}
    [[ $width =~ ^[1-9][0-9]{0,2}$ ]] && (( width <= 160 )) || exit 2
fi
expected=${LING_IMAGE_ID:-sha256:ecb240fcb65790cdc5516e0de1745c01da5003f644bc3b6cbdbcde3d703909e0}
actual=$(docker image inspect -f '{{.Id}}' ling33-vllm:dev872)
if [[ $actual != "$expected" ]]; then echo "vLLM image differs from expected $expected" >&2; exit 1; fi
echo '3844a86d7cfa1842c7e9d149f157a73fb74dfac34d759f6afe5d5ceda5cd620a  /models/hf/Xylolabs__Ling-3.3-flash-NVFP4/model.safetensors.index.json
bdc1068b529c502826469ef836f6aba9fc5aa2e4b1dedb4f155cf004171c61f9  /models/hf/Ling-3.3-flash-dspark-vllm/draft_model.safetensors.index.json' | sha256sum -c
if ss -H -lnt 'sport = :18137' | grep -q .; then echo "Port 18137 occupied" >&2; exit 1; fi
if docker ps -a --format '{{.Names}}' |grep -q '^ling33-local-'; then echo "Existing test container" >&2; exit 1; fi
nvidia-smi --query-gpu=name,uuid,memory.free --format=csv
if [[ $profile == pair ]] && [[ -e /dev/shm/ling33-local ]]; then
    echo "Shared buffer exists. Check its owner before starting the RTX worker." >&2
    exit 1
fi
