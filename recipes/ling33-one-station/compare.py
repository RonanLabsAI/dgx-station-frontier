"""Validate timing completeness and summarize independent serving runs."""
import json
import statistics
import sys
from pathlib import Path


def report(directory: Path):
    def read(filename):
        return json.loads((directory / filename).read_text())

    b = read("bench.json")
    q = read("quality.json")
    assert len(q["results"]) == 16
    assert q["passed"] == sum(r["passed"] for r in q["results"])
    assert all("EXCEPTION:" not in r["detail"] for r in q["results"])
    print(directory.name, "quality", q["passed"], [r["id"] for r in q["results"] if not r["passed"]])
    for domain, sample in b["c1"].items():
        runs = sample["runs"]
        assert len(runs) == 3 and all(r["completion_tokens"] == 256 for r in runs)
        assert statistics.median(r["decode_tps"] for r in runs) == sample["decode_tps_median"]
        print(domain, sample["decode_tps_median"], sample["spec"].get("accept_len"), "accepted")
    for conc, sample in b["batch"].items():
        assert len(sample["runs"]) == 2
        assert all(r["total_tokens"] == 256 * int(conc) for r in sample["runs"])
        print("C" + conc, sample["agg_tps_median"])
    for sample in b["prefill"].values():
        assert len(sample["runs"]) == 3
        print("prompt tokens", [r["prompt_tokens"] for r in sample["runs"]], sample["prefill_tps_median"])
    verify = read("verify.json")
    print("retrieval", verify["prompt_tokens"], verify["pass"])
    if (directory / "long.json").exists():
        check = read("long.json")
        print("retrieval", check["prompt_tokens"], check["pass"])
    print("thinking retries", verify["math_03_thinking"]["pass"], read("code_retry.json")["pass"])


for arg in sys.argv[1:]:
    report(Path(arg))
