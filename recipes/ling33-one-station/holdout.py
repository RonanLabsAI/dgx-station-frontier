"""Eight new prompts excluded from cache calibration and width selection."""
import json
import statistics
from pathlib import Path

from bench import stream_one

cases = [
    "Write a narrative history of the development of marine chronometers with examples and historical context.",
    "Implement a well documented TypeScript binary heap supporting decrease-key and removal by handle. Include tests.",
    "Derive the normal equations for least squares from scratch, with a worked example and geometric interpretation.",
    "Write a detailed introductory chapter explaining tectonic plates and the geology of the California coast.",
    "Write runnable Python to parse and report a large file of JSON events with bounded memory and unit tests.",
    "Give a detailed proof of the law of total variance, then apply it to several distinct examples.",
    "Explain how a sailplane gains energy from a thermal, with examples for a student pilot and physical intuition.",
    "Build a complete Go example of a bounded worker pool with context cancellation, retries, cleanup and tests.",
]
runs = []
for i, task in enumerate(cases):
    sample = stream_one("http://127.0.0.1:18137/v1", "ling-3.3-flash", task, 512)
    assert sample["completion_tokens"] == 512
    runs.append(sample)
    print(i, sample["decode_tps"], flush=True)
result = {"runs": runs, "decode_median": statistics.median(r["decode_tps"] for r in runs),
          "wall_tps": 4096 / sum(r["wall_s"] for r in runs)}
print("holdout median", result["decode_median"], "end to end", round(result["wall_tps"], 2))
Path("holdout.json").write_text(json.dumps(result, indent=2))
