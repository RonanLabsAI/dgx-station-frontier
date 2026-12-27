"""Rank expert rows by observed GB300 cache misses on calibration prompts only."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--width", type=int, default=160)
args = parser.parse_args()
assert 1 <= args.width <= 176
layers = json.loads(args.source.read_text())["layers"]
assert set(map(int, layers)) == set(range(4, 64))
output = {}
misses = total = covered = fraction = 0
for key, rec in layers.items():
    m, r = rec["miss"], rec["routes"]
    assert len(m) == len(r) == 512 and sum(r) > 0
    # Favor experts with repeated misses. Break ties toward less-frequently used rows.
    order = sorted(range(512), key=lambda i: (-m[i], r[i], i))
    output[key] = {"warm": order[:args.width]}
    misses += sum(m)
    total += sum(r)
    covered += sum(m[i] for i in order[:args.width])
    fraction += sum(r[i] for i in order[:args.width])
args.output.write_text(json.dumps({"layers": output}, indent=1))
print(f"{misses}/{total} copies per route ({misses / total:.2%}), "
      f"warm map covers {covered/max(misses, 1):.2%} of misses, {fraction / total:.2%} of routes")
