#!/usr/bin/env python3
"""Deterministic 12-task quality & sanity verifier for GLM-5.4 optimizations.

Verifies exact code execution, math answers, logic, and structured JSON output under greedy decoding
(temperature=0, seed=42) to prove every speed optimization preserves model accuracy and stability.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


TASKS = [
    {
        "id": "math_01",
        "kind": "int",
        "prompt": "Compute 347 * 892 - 19453. Reply with ONLY the final integer.",
        "expected": 347 * 892 - 19453,
    },
    {
        "id": "math_02",
        "kind": "int",
        "prompt": "A train travels 180 km at 60 km/h and then 180 km at 90 km/h. What is its average speed in km/h? Reply with ONLY the integer.",
        "expected": 72,
    },
    {
        "id": "math_03",
        "kind": "int",
        "prompt": "How many positive integers n <= 1000 are divisible by 3 or 5, but NOT by 15? Reply with ONLY the integer.",
        "expected": sum(1 for n in range(1, 1001) if (n % 3 == 0) ^ (n % 5 == 0)),
    },
    {
        "id": "math_04",
        "kind": "int",
        "prompt": "What is the remainder when 2^100 is divided by 13? Reply with ONLY the integer.",
        "expected": pow(2, 100, 13),
    },
    {
        "id": "math_05",
        "kind": "int",
        "prompt": "Find the sum of all prime numbers strictly less than 50. Reply with ONLY the integer.",
        "expected": sum(p for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]),
    },
    {
        "id": "logic_01",
        "kind": "substring",
        "prompt": "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Who is the second tallest? Reply with ONLY the name.",
        "expected": "Alice",
    },
    {
        "id": "logic_02",
        "kind": "int",
        "prompt": "If 5 machines take 5 minutes to make 5 widgets, how many minutes does it take 100 machines to make 100 widgets? Reply with ONLY the integer.",
        "expected": 5,
    },
    {
        "id": "json_01",
        "kind": "json",
        "prompt": 'Return ONLY valid JSON with keys "model" ("GLM-5.4"), "layers" (78), "loop_layers" (28), and "cycles" (2). No markdown.',
        "expected": {"model": "GLM-5.4", "layers": 78, "loop_layers": 28, "cycles": 2},
    },
    {
        "id": "code_01",
        "kind": "python",
        "prompt": "Write ONLY a Python function `def merge_intervals(intervals):` that merges overlapping closed `[start, end]` intervals and returns them sorted by start. No markdown fences or prose.",
        "test": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "code_02",
        "kind": "python",
        "prompt": "Write ONLY a Python function `def lru_eval(cap, ops):` implementing an LRU cache of capacity `cap`. `ops` is a list of tuples `('put', k, v)` or `('get', k)`. Return the list of results of all `'get'` calls (return -1 on miss). No markdown fences or prose.",
        "test": (
            "res = lru_eval(2, [('put',1,10),('put',2,20),('get',1),('put',3,30),('get',2),('put',4,40),('get',1),('get',3),('get',4)])\n"
            "assert res == [10, -1, -1, 30, 40], res\n"
        ),
    },
    {
        "id": "code_03",
        "kind": "python",
        "prompt": "Write ONLY a Python function `def topo_sort(n, edges):` returning a lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)`, or `[]` if a cycle exists. No markdown fences or prose.",
        "test": (
            "assert topo_sort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]\n"
            "assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []\n"
            "assert topo_sort(3, [(2,0)]) == [1,2,0]\n"
        ),
    },
    {
        "id": "code_04",
        "kind": "python",
        "prompt": "Write ONLY a Python function `def max_subarray_sum(nums):` returning the maximum contiguous subarray sum for a non-empty list of integers (may be all negative). No markdown fences or prose.",
        "test": (
            "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\n"
            "assert max_subarray_sum([-5,-2,-8]) == -2\n"
            "assert max_subarray_sum([7]) == 7\n"
        ),
    },
]


def call_model(base_url: str, model: str, prompt: str, enable_thinking: bool = False) -> tuple[str, float, int]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1536,
        "temperature": 0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    dt = time.monotonic() - t0
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    return content, dt, resp.get("usage", {}).get("completion_tokens", 0)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def grade(task: dict, text: str) -> tuple[bool, str]:
    kind = task["kind"]
    if kind == "int":
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        if not nums:
            return False, f"no int in {text!r}"
        got = int(nums[-1])
        return got == task["expected"], f"got={got} expected={task['expected']}"
    if kind == "substring":
        ok = task["expected"].lower() in text.lower()
        return ok, f"text={text[:80]!r}"
    if kind == "json":
        clean = extract_code(text)
        try:
            obj = json.loads(clean)
        except Exception as e:
            return False, f"json parse err: {e} ({clean[:80]!r})"
        return obj == task["expected"], f"got={obj}"
    if kind == "python":
        code = extract_code(text) + "\n\n" + task["test"]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            path = tf.name
        try:
            p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
            return p.returncode == 0, (p.stderr.strip() or "ok")[:160]
        except Exception as e:
            return False, str(e)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    return False, "unknown kind"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results = []
    passed = 0
    t_total = 0.0
    tok_total = 0
    for task in TASKS:
        text, dt, toks = call_model(args.base_url, args.model, task["prompt"])
        ok, detail = grade(task, text)
        passed += int(ok)
        t_total += dt
        tok_total += toks
        results.append({"id": task["id"], "passed": ok, "detail": detail, "wall_s": round(dt, 3), "tokens": toks, "output": text[:300]})
        print(f"[{args.tag}] {task['id']:<8} {'PASS' if ok else 'FAIL'} ({dt:.2f}s, {toks} tok) {detail}", flush=True)

    summary = {
        "tag": args.tag,
        "passed": passed,
        "total": len(TASKS),
        "wall_s": round(t_total, 3),
        "total_tokens": tok_total,
        "results": results,
    }
    print(f"[{args.tag}] QUALITY: {passed}/{len(TASKS)} passed in {t_total:.2f}s ({tok_total} tok)", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
