"""Use only disjoint prompts to select the RTX-resident experts."""
import json
import time
from pathlib import Path

from bench import stream_one

prompts = [
    "Give a clear illustrated explanation in words of why the seasons change.",
    "Write a SQL schema for a lending library, including constraints.",
    "Explain the proof that there are infinitely many prime numbers.",
    "Design a test plan for a new compiler optimization.",
    "Write a vegetarian cookbook introduction for a family of four.",
    "Develop Rust code to parse a UTF-8 delimited text file.",
    "Calculate expected waiting times for two heads in a row in coin tosses.",
    "Write a dialogue between a sailor and a geologist.",
    "What are the tradeoffs of log structured storage?",
    "Explain the derivative of the logistic function with full working.",
    "In Python implement a stable bottom-up merge sort.",
    "Compare alternating and direct current for a school class.",
]
path = Path("dump")


def get_stats():
    path.touch()
    for _ in range(30):
        if not path.exists():
            return json.loads(Path("stats.json").read_text())
        time.sleep(0.5)
    raise TimeoutError("missing cache stats")


start = get_stats()
runs = []
for prompt in prompts:
    runs.append(stream_one("http://127.0.0.1:18137/v1", "ling-3.3-flash", prompt, 128))
    print(prompt[:25], runs[-1]["decode_tps"], flush=True)
end = get_stats()
assert len(start) == len(end) == 60
layers = {}
for lid, rec in end.items():
    counts = {key: [x - y for x, y in zip(rec[key], start[lid][key])] for key in ("miss", "routes")}
    layers[lid] = counts
Path("calibration.json").write_text(json.dumps({"runs": runs, "layers": layers}))
