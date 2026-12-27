#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/$1"
[[ "$2" =~ ^[0-9]+$ ]] && (( $2 > 0 && $2 <= 160 )) || exit 2
echo "$2" > width.tmp
mv width.tmp width
for i in {1..100}; do
    if [[ ! -e width ]]; then echo "$2" > active_width; exit 0; fi
    sleep 0.1
done
exit 1
