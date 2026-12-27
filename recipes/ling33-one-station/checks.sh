#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for f in *.sh; do bash -n "$f"; done
sha256sum -c overlays.sha256
python3 -m compileall -q .
own=(repeat.py bench.py calibrate.py code_retry.py compare.py counters.py holdout.py inject.py ling_cache.py ling_peer.py long.py map.py quality_check.py series.py verify.py)
uvx ruff check "${own[@]}"
uvx ruff check --select E9,F63,F7,F82 trt.py peer_tier_v4.py geometry.py server.py
uvx mypy --ignore-missing-imports --follow-imports=skip "${own[@]}"
