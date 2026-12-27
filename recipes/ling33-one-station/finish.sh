#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=$1
id=$2
[[ $(docker inspect -f '{{.Id}}' "ling33-local-$tag") == "$id" ]]
docker stop -t 35 "$id"
docker logs "$id" > "$tag/server.log" 2>&1
docker rm "$id"
