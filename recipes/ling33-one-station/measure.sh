#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
tag=$1
cd "$root/$tag"
args=(--base-url http://127.0.0.1:18137/v1 --model ling-3.3-flash --tag "$tag")
python3 "$root/quality_check.py" "${args[@]}" --out quality.json
python3 "$root/bench.py" "${args[@]}" --mode full --ntok 256 --concs "${CONCS:-4,8}" --out bench.json
python3 "$root/verify.py"
python3 "$root/code_retry.py"
touch dump
sleep 2
docker logs "ling33-local-$tag" >& server.log
