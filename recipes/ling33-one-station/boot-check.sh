#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=$1
docker logs "ling33-local-$tag" > "$tag/server.log" 2>&1
grep 'Ling cache built' "$tag/server.log"
grep 'Available KV cache memory' "$tag/server.log"
grep 'Ling check layer=' "$tag/server.log"|tail -3 || true
curl -fsS http://127.0.0.1:18137/health
