#!/usr/bin/env python3
"""Ling-3.3-flash Station benchmark harness (vLLM & SGLang OpenAI-compatible).

Measures:
  - C1 decode tok/s across prose, code, and math (UUID-nonced, ignore_eos=True, 256 tok, thinking off)
  - Concurrent aggregate & per-stream decode tok/s (C2/C4/C8/C16)
  - Unique-prefix prefill tok/s & TTFT (8K / 32K / 64K)
  - Speculative decoding mean acceptance length from /metrics (vLLM & SGLang)
  - Streaming TTFT and inter-token TPOT for C1

Usage:
  python3 bench.py --base-url http://127.0.0.1:18137/v1 --model ling-3.3-flash --tag iter01 --mode quick --out runs/iter01.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import threading
import time
import urllib.request
import uuid
from datetime import UTC, datetime

PROMPTS = {
    "prose": (
        "Write a long, flowing essay on why careful engineers keep written records of their experiments, "
        "how those records build intellectual humility, and what a good lab notebook looks like. Nonce: {n}"
    ),
    "code": (
        "Write a complete, well-documented Python module implementing an in-memory B+ tree with insert, "
        "delete, range_query, and bulk_load methods, including helper classes and type annotations. Nonce: {n}"
    ),
    "math": (
        "Derive step by step the eigenvalues, eigenvectors, matrix exponential, and closed-form solution "
        "to a 3x3 coupled linear ODE system with damping and periodic forcing. Show all algebra. Nonce: {n}"
    ),
}

WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu"]


def _metrics_url(base_url: str) -> str:
    return re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/metrics"


def scrape_spec_metrics(base_url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(_metrics_url(base_url), timeout=5) as r:
            txt = r.read().decode("utf-8", "ignore")
    except (OSError, ValueError):
        return {}
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "sglang:spec_accept_length",
            "sglang:spec_accept_rate",
        ):
            if line.startswith((key + "{", key + " ")):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[1])
                    except ValueError:
                        pass
    return out


def spec_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    res: dict[str, float] = {}
    dd = after.get("vllm:spec_decode_num_drafts_total", 0.0) - before.get("vllm:spec_decode_num_drafts_total", 0.0)
    da = after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - before.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    dt = after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - before.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    if dd > 0:
        res["vllm_drafts"] = dd
        res["vllm_accepted"] = da
        res["vllm_draft_tokens"] = dt
        res["accept_len"] = round(1.0 + da / dd, 3)
        if dt > 0:
            res["accept_rate"] = round(da / dt, 4)
    if "sglang:spec_accept_length" in after:
        res["sglang_accept_len"] = round(after["sglang:spec_accept_length"], 3)
    if "sglang:spec_accept_rate" in after:
        res["sglang_accept_rate"] = round(after["sglang:spec_accept_rate"], 4)
    return res


def post_chat(base_url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stream_one(base_url: str, model: str, prompt: str, max_tokens: int, ignore_eos: bool = True) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    chunks = 0
    comp_tokens = 0
    prompt_tokens = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if usage:
                comp_tokens = usage.get("completion_tokens", comp_tokens)
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
                    text_parts.append(c)
    t_end = time.monotonic()
    wall = t_end - t0
    ttft = (t_first - t0) if t_first is not None else wall
    decode_s = max(t_end - (t_first if t_first is not None else t0), 1e-6)
    tok = comp_tokens if comp_tokens > 0 else chunks
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": tok,
        "wall_s": round(wall, 4),
        "ttft_s": round(ttft, 4),
        "output_tps": round(tok / wall, 2),
        "decode_tps": round(max(tok - 1, 1) / decode_s, 2),
        "sample_prefix": "".join(text_parts)[:120],
    }


def batch_decode(base_url: str, model: str, conc: int, ntok: int) -> dict:
    results: list[dict | None] = [None] * conc

    def worker(i: int) -> None:
        prompt = PROMPTS["prose"].format(n=uuid.uuid4().hex)
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": ntok,
            "temperature": 0,
            "seed": 42,
            "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.monotonic()
        resp = post_chat(base_url, body, timeout=600)
        dt = time.monotonic() - t0
        ct = resp["usage"]["completion_tokens"]
        results[i] = {"tokens": ct, "wall_s": dt, "tps": ct / dt}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    total_tok = sum(r["tokens"] for r in results if r)
    per_stream = [r["tps"] for r in results if r]
    return {
        "conc": conc,
        "total_tokens": total_tok,
        "wall_s": round(wall, 4),
        "agg_tps": round(total_tok / wall, 2),
        "per_stream_median_tps": round(statistics.median(per_stream), 2),
    }


def prefill_probe(base_url: str, model: str, target_tokens: int) -> dict:
    rnd = random.Random(uuid.uuid4().int)
    body_txt = " ".join(rnd.choice(WORDS) + str(rnd.randint(0, 99)) for _ in range(int(target_tokens / 2.6)))
    prompt = f"[{uuid.uuid4().hex}] Read the following log and reply with OK.\n{body_txt}\nReply OK."
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.monotonic()
    resp = post_chat(base_url, payload, timeout=1800)
    dt = time.monotonic() - t0
    pt = resp["usage"]["prompt_tokens"]
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": pt,
        "latency_s": round(dt, 4),
        "prefill_tps": round(pt / dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    ap.add_argument("--ntok", type=int, default=256)
    ap.add_argument("--concs", default="")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    reps = 2 if args.mode == "quick" else 3
    concs = [int(x) for x in args.concs.split(",") if x.strip()] if args.concs else (
        [4, 8] if args.mode == "quick" else [2, 4, 8, 16]
    )
    prefills = [8192] if args.mode == "quick" else [8192, 23500]  # Ling tokenizes 23,500 target units to about 32,500 actual tokens.

    # Warm-up
    _ = stream_one(args.base_url, args.model, PROMPTS["prose"].format(n="warmup"), 32, ignore_eos=False)

    record: dict = {
        "tag": args.tag,
        "mode": args.mode,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "c1": {},
        "batch": {},
        "prefill": {},
    }

    for domain in ("prose", "code", "math"):
        m0 = scrape_spec_metrics(args.base_url)
        runs = [
            stream_one(args.base_url, args.model, PROMPTS[domain].format(n=uuid.uuid4().hex), args.ntok, ignore_eos=True)
            for _ in range(reps)
        ]
        m1 = scrape_spec_metrics(args.base_url)
        dec_med = round(statistics.median(r["decode_tps"] for r in runs), 2)
        out_med = round(statistics.median(r["output_tps"] for r in runs), 2)
        ttft_med = round(statistics.median(r["ttft_s"] for r in runs), 4)
        sd = spec_delta(m0, m1)
        record["c1"][domain] = {
            "decode_tps_median": dec_med,
            "output_tps_median": out_med,
            "ttft_s_median": ttft_med,
            "spec": sd,
            "runs": runs,
        }
        acc = sd.get("accept_len", sd.get("sglang_accept_len", "-"))
        print(
            f"[{args.tag}] C1 {domain:<5}: decode={dec_med:6.2f} tok/s  output={out_med:6.2f} tok/s  "
            f"ttft={ttft_med:.3f}s  accept_len={acc}",
            flush=True,
        )

    for c in concs:
        # Warm shape for every concurrency so cold JIT never skews batch timing
        _ = batch_decode(args.base_url, args.model, c, 16)
        b_runs = [batch_decode(args.base_url, args.model, c, args.ntok) for _ in range(1 if args.mode == "quick" else 2)]
        agg_med = round(statistics.median(r["agg_tps"] for r in b_runs), 2)
        ps_med = round(statistics.median(r["per_stream_median_tps"] for r in b_runs), 2)
        record["batch"][str(c)] = {"agg_tps_median": agg_med, "per_stream_median_tps": ps_med, "runs": b_runs}
        print(f"[{args.tag}] C{c:<2} batch : agg={agg_med:7.2f} tok/s  per-stream={ps_med:6.2f} tok/s", flush=True)

    if not args.skip_prefill:
        for plen in prefills:
            _ = prefill_probe(args.base_url, args.model, plen)  # warm prefill kernel
            p_runs = [prefill_probe(args.base_url, args.model, plen) for _ in range(2 if args.mode == "quick" else 3)]
            p_med = round(statistics.median(r["prefill_tps"] for r in p_runs), 1)
            l_med = round(statistics.median(r["latency_s"] for r in p_runs), 3)
            record["prefill"][str(plen)] = {"prefill_tps_median": p_med, "latency_s_median": l_med, "runs": p_runs}
            print(f"[{args.tag}] PREFILL {plen:>5}: {p_med:8.1f} tok/s  latency={l_med:.3f}s", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(record, f, indent=2)
        print(f"[{args.tag}] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
