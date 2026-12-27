#!/usr/bin/env bash
# Launch only. Use a fresh copy of this kit on an idle Station.
set -euo pipefail
cd "$(dirname "$0")"
profile=${1:?expected gb3, gb4, gb5 or pair}
bash preflight.sh "$profile"
bash compile.sh
if [[ $profile == pair ]]; then
    bash compile-pack.sh
    bash sidecar.sh
    bash side-ready.sh
fi
case "$profile" in
    gb3) DRAFT=3 EXTRA=64 BATCH=16384 FRAC=0.98 CACHE_MAX=32 WARMUP=false bash launch.sh gb3 ;;
    gb4) DRAFT=4 EXTRA=64 BATCH=16384 FRAC=0.98 CACHE_MAX=32 SPLIT=1 WARMUP=false bash launch.sh gb4 ;;
    gb5) DRAFT=5 EXTRA=64 BATCH=16384 FRAC=0.98 CACHE_MAX=32 SPLIT=1 SMALL_PREFILL=160 WARMUP=false bash launch.sh gb5 ;;
    pair) PEER=1 DRAFT=4 EXTRA=64 BATCH=16384 FRAC=0.98 CACHE_MAX=32 SPLIT=1 WARMUP=false bash launch.sh pair ;;
esac
bash watch.sh "$profile"
bash boot-check.sh "$profile"
if [[ $profile == pair ]]; then
    bash set-width.sh pair "${WIDTH:-96}"
    python3 counters.py
fi
