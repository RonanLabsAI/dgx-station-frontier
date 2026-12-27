#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for i in {1..240}; do
    docker logs ling33-local-sidecar > peer/sidecar.log 2>&1
    if ! docker inspect -f '{{.State.Running}}' ling33-local-sidecar | grep -q true; then
        tail -24 peer/sidecar.log
        exit 1
    fi
    if grep -q '^serving' peer/sidecar.log; then
        tail -4 peer/sidecar.log
        exit 0
    fi
    if (( i%12==1 )); then date; tail -1 peer/sidecar.log; fi
    sleep 4
done
exit 2
