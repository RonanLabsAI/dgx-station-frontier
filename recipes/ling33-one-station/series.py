"""Paired, fixed-prompt tuning sweep. Read the health counters before and after every arm."""
import argparse
import json
import statistics
import struct
import time
from pathlib import Path

from bench import PROMPTS, stream_one

parser = argparse.ArgumentParser()
parser.add_argument("--widths", type=str, default="gb")
parser.add_argument("--tokens", type=int, default=192)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--out", default="series.json")
opts = parser.parse_args()
url = "http://127.0.0.1:18137/v1"
model = "ling-3.3-flash"


def counters():
    with open("/dev/shm/ling33-local", "rb") as f:
        values = struct.unpack("<7q", f.read(56))
    if values[0] != values[1] or values[2]:
        raise RuntimeError(f"Bad peer sequence or timeout {values}")
    return values


def stats():
    path = Path("dump")
    path.touch()
    for _ in range(60):
        if not path.exists():
            data = json.loads(Path("stats.json").read_text())
            return [sum(sum(v[field]) for v in data.values()) for field in ("miss", "routes")]
        time.sleep(.1)
    raise TimeoutError("cache state dump")


results = []
for width in opts.widths.split(","):
    if width != "gb":
        Path("width.tmp").write_text(width)
        Path("width.tmp").rename("width")
        for _ in range(60):
            if not Path("width").exists():
                break
            time.sleep(.1)
        else:
            raise TimeoutError("worker did not apply width")
    stream_one(url, model, "Give a brief history of the bicycle.", 96)
    begin = stats()
    before = counters() if width != "gb" else None
    measurements = {}
    for name, prompt in PROMPTS.items():
        measurements[name] = [
            stream_one(url, model, prompt.format(n=f"f3e44db6a694447aacab6c54cd7ad7{i:02d}"), opts.tokens)
            for i in range(opts.reps)]
    end = stats()
    speeds = {k: round(statistics.median(v["decode_tps"] for v in runs), 2) for k, runs in measurements.items()}
    row = {"width": width, "speed": speeds, "runs": measurements, "copies": end[0]-begin[0], "routes": end[1]-begin[1]}
    if before:
        delta = [y-x for x, y in zip(before, counters())]
        row["peer"] = delta
        print("calls, completed, timeouts, rows, tokens, wait_ns, waits", delta)
    print(width, speeds, "copies", row["copies"], "routes", row["routes"], flush=True)
    results.append(row)
    Path(opts.out).write_text(json.dumps(results, indent=2))
