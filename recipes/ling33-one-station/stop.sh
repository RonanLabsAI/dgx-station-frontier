#!/usr/bin/env bash
# Stop only the named test profile and (for pair) its worker. Check full IDs first.
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?profile}
case "$tag" in gb3|gb4|gb5|pair) ;; *) exit 2;; esac
main=${2:?full main container ID}
if [[ $tag == pair ]]; then
    side=${3:?full RTX container ID}
    [[ $(docker inspect -f '{{.Id}}' ling33-local-sidecar) == "$side" ]]
fi
bash finish.sh "$tag" "$main"
if [[ $tag == pair ]]; then
    mkdir -p peer
    docker logs "$side" > peer/sidecar.log 2>&1
    docker exec "$side" python3 -c 'import os,stat; p="/dev/shm/ling33-local"; s=os.lstat(p); assert stat.S_ISREG(s.st_mode) and s.st_size==536576; os.unlink(p)'
    docker stop -t 15 "$side"
    docker rm "$side"
fi
nvidia-smi --query-gpu=name,memory.used --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
