#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
docker run --network none --rm -v "$PWD:/kit" --user "$(id -u):$(id -g)" --entrypoint nvcc ling33-vllm:dev872 -arch=sm_103 -O3 -shared -Xcompiler -fPIC /kit/cache.cu -o /kit/cache.so
