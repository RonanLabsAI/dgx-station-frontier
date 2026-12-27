#!/usr/bin/env bash
set -eu
tag=$1
cd "$(dirname "$0")"
for i in {1..220}; do
  if ! docker inspect -f '{{.State.Running}}' "ling33-local-$tag"|grep -q true; then
    docker logs "ling33-local-$tag" >& "$tag/server.log"
    grep -E '(RuntimeError|ValueError|Error:|Exception:|Assertion)' "$tag/server.log" |tail -10; exit 1
  fi
  if curl -fs --max-time 4 http://127.0.0.1:18137/health >/dev/null; then
    docker logs "ling33-local-$tag" >& "$tag/server.log"
    echo READY; exit 0
  fi
  if ((i%12==1)); then date; docker logs --tail 1 "ling33-local-$tag" 2>&1|tr '\r' '\n'|tail -1|cut -c1-180; fi
  sleep 5
done
exit 2
