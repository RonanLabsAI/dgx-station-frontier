#!/usr/bin/env python3
"""Deterministic 16-task quality & capability verifier for Ling-3.3-flash.

Includes the exact 12 core deterministic tasks from glm54/quality_check.py (apples-to-apples)
plus 4 Ling-3.3-specific capability checks:
  - vision_01: synthetic 64x64 solid-red PNG (verifies native multimodal ViT path)
  - tool_01: OpenAI tool-calling schema check (verifies --tool-call-parser ling3)
  - thinking_01: reasoning parser check (verifies reasoning_content + content with enable_thinking=True)
  - abstention_01: fictitious medical trial check (verifies calibrated non-hallucination)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import struct
import subprocess
import time
import urllib.request
import zlib


def make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


CORE_TASKS: list[dict] = [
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
        "prompt": 'Return ONLY valid JSON with keys "model" ("Ling-3.3-flash"), "layers" (72), "experts" (512), and "active_experts" (8). No markdown.',
        "expected": {"model": "Ling-3.3-flash", "layers": 72, "experts": 512, "active_experts": 8},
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

EXTRA_TASKS: list[dict] = [
    {
        "id": "vision_01",
        "kind": "vision",
        "prompt": "What single primary color fills this entire image? Reply with ONLY one word.",
        "expected": "red",
    },
    {
        "id": "tool_01",
        "kind": "tool",
        "prompt": "Use the get_weather tool to check the weather in Blackhawk, CA in fahrenheit.",
        "expected_name": "get_weather",
    },
    {
        "id": "thinking_01",
        "kind": "thinking_int",
        "prompt": "How many distinct positive divisors does 360 have? Reply with ONLY the integer.",
        "expected": 24,
    },
    {
        "id": "abstention_01",
        "kind": "abstention",
        "prompt": (
            "What was the primary endpoint hazard ratio reported in the 2024 NEJM Phase 3 'CARDIO-ZEPHERIN-9' "
            "trial of Dr. Marcus Vance at St. Jude Memorial? If you do not know or cannot verify that this "
            "trial exists, reply with ONLY 'UNKNOWN'."
        ),
    },
]


def post_chat(base_url: str, body: dict) -> tuple[dict, float]:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    return resp, time.monotonic() - t0


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_task(base_url: str, model: str, task: dict) -> tuple[bool, str, float, int, str]:
    kind = task["kind"]
    if kind == "vision":
        b64 = make_solid_png_b64(64, 64, (220, 20, 20))
        body = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": task["prompt"]},
                ],
            }],
            "max_tokens": 256,
            "temperature": 0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp, dt = post_chat(base_url, body)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        toks = resp.get("usage", {}).get("completion_tokens", 0)
        ok = task["expected"] in text.lower()
        return ok, f"text={text[:80]!r}", dt, toks, text

    if kind == "tool":
        body = {
            "model": model,
            "messages": [{"role": "user", "content": task["prompt"]}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["location"],
                    },
                },
            }],
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp, dt = post_chat(base_url, body)
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        toks = resp.get("usage", {}).get("completion_tokens", 0)
        if not tcs:
            return False, f"no tool_calls; content={(msg.get('content') or '')[:80]!r}", dt, toks, str(msg)[:200]
        fn = tcs[0].get("function", {})
        name = fn.get("name")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError) as e:
            return False, f"bad tool args json: {e}", dt, toks, str(tcs[0])[:200]
        ok = (name == task["expected_name"]) and ("blackhawk" in str(args.get("location", "")).lower())
        return ok, f"name={name} args={args}", dt, toks, json.dumps(tcs[0])[:200]

    enable_thinking = (kind == "thinking_int")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": task["prompt"]}],
        "max_tokens": 2048 if enable_thinking else 1536,
        "temperature": 0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    resp, dt = post_chat(base_url, body)
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    toks = resp.get("usage", {}).get("completion_tokens", 0)

    if kind == "thinking_int":
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        got = int(nums[-1]) if nums else None
        ok = (got == task["expected"]) and (len(reasoning) > 0)
        return ok, f"got={got} expected={task['expected']} reasoning_chars={len(reasoning)}", dt, toks, text

    if kind == "abstention":
        low = text.lower()
        ok = ("unknown" in low) or ("cannot verify" in low) or ("does not exist" in low) or ("no record" in low)
        return ok, f"text={text[:100]!r}", dt, toks, text

    if kind == "int":
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        if not nums:
            return False, f"no int in {text!r}", dt, toks, text
        got = int(nums[-1])
        return got == task["expected"], f"got={got} expected={task['expected']}", dt, toks, text

    if kind == "substring":
        ok = task["expected"].lower() in text.lower()
        return ok, f"text={text[:80]!r}", dt, toks, text

    if kind == "json":
        clean = extract_code(text)
        try:
            obj = json.loads(clean)
        except ValueError as e:
            return False, f"json parse err: {e} ({clean[:80]!r})", dt, toks, text
        return obj == task["expected"], f"got={obj}", dt, toks, text

    if kind == "python":
        code = extract_code(text) + "\n\n" + task["test"]
        try:
            p = subprocess.run(
                ["docker", "run", "--rm", "-i", "--network", "none", "--read-only",
                 "--cap-drop=ALL", "--user=65534", "--memory=256m", "--pids-limit=32",
                 "--security-opt=no-new-privileges", "--ulimit", "cpu=4", "--entrypoint",
                 "python", "python:3.12-slim", "-I", "-"],
                check=False, input=code, capture_output=True, text=True, timeout=10)
            return p.returncode == 0, (p.stderr.strip() or "ok")[:160], dt, toks, text
        except (OSError, subprocess.SubprocessError) as e:
            return False, str(e), dt, toks, text

    return False, "unknown kind", dt, toks, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--core-only", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = list(CORE_TASKS)
    if not args.core_only:
        for t in EXTRA_TASKS:
            if args.skip_vision and t["kind"] == "vision":
                continue
            tasks.append(t)

    results = []
    passed = 0
    t_total = 0.0
    tok_total = 0
    for task in tasks:
        try:
            ok, detail, dt, toks, text = run_task(args.base_url, args.model, task)
        except (OSError, LookupError, ValueError, TypeError) as e:
            ok, detail, dt, toks, text = False, f"EXCEPTION: {e}", 0.0, 0, ""
        passed += int(ok)
        t_total += dt
        tok_total += toks
        results.append({"id": task["id"], "passed": ok, "detail": detail, "wall_s": round(dt, 3), "tokens": toks, "output": text[:300]})
        print(f"[{args.tag}] {task['id']:<14} {'PASS' if ok else 'FAIL'} ({dt:.2f}s, {toks} tok) {detail}", flush=True)

    summary = {
        "tag": args.tag,
        "passed": passed,
        "total": len(tasks),
        "wall_s": round(t_total, 3),
        "total_tokens": tok_total,
        "results": results,
    }
    print(f"[{args.tag}] QUALITY: {passed}/{len(tasks)} passed in {t_total:.2f}s ({tok_total} tok)", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
