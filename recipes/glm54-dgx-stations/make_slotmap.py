#!/usr/bin/env python3
"""Generate per-layer GB300 HBM slot maps and RTX PRO 6000 warm-tier rowmaps for GLM-5.4.

GLM-5.4 (GlmLoopForConditionalGeneration) has 75 physical MoE layers (layers 3..77):
  - Prelude: layers 3..25  (23 MoE layers, executed 1x per token)
  - Looped:  layers 26..53 (28 MoE layers, executed 2x per token -> 56/103 = 54.4% of MoE compute)
  - Coda:    layers 54..77 (24 MoE layers, executed 1x per token)

Modes:
  1. loop_weighted: allocate total HBM slot budget with higher weight on looped layers 26..53.
  2. native_loop:   pin 100% of looped layers (or a subset) natively in HBM, allocate remaining slots to prelude/coda.
  3. from_hist:     given a measured miss-histogram JSON (/wcap/miss-hist-*.json), greedily assign
                    RTX PRO 6000 warm-tier experts and/or HBM slots by maximum marginal miss reduction per byte.
"""
from __future__ import annotations

import argparse
import json
import math
import os


PRELUDE = list(range(3, 26))   # 23 layers
LOOPED = list(range(26, 54))   # 28 layers (executed 2x per token)
CODA = list(range(54, 78))     # 24 layers
ALL_MOE = PRELUDE + LOOPED + CODA  # 75 layers


def round_down_16(x: int) -> int:
    return max(16, (x // 16) * 16)


def make_loop_weighted_slots(total_slots: int, loop_slots: int, min_outer: int = 64) -> dict[str, int]:
    """Give `loop_slots` (up to 256) to each of the 28 looped layers, distribute remainder across 47 outer layers."""
    loop_s = min(256, max(min_outer, round_down_16(loop_slots)))
    rem = total_slots - len(LOOPED) * loop_s
    outer_layers = PRELUDE + CODA
    base_outer = max(min_outer, round_down_16(rem // len(outer_layers)))
    # Top up extra 16-slot increments to early/late layers if budget remains
    slots = {l: loop_s for l in LOOPED}
    for l in outer_layers:
        slots[l] = base_outer
    leftover = total_slots - sum(slots.values())
    idx = 0
    while leftover >= 16:
        l = outer_layers[idx % len(outer_layers)]
        if slots[l] + 16 <= 256:
            slots[l] += 16
            leftover -= 16
        idx += 1
        if idx > len(outer_layers) * 16:
            break
    return {str(l): slots[l] for l in sorted(slots)}


def make_warm_rowmap_from_hist(
    hist_path: str,
    max_experts: int,
    exclude_layers: set[int] | None = None,
    loop_weight: float = 1.0,
    min_per_layer: int = 0,
    max_per_layer: int = 192,
) -> dict:
    """Select up to `max_experts` (layer, expert) pairs with highest miss counts for the RTX PRO 6000 warm tier.

    Note: histograms collected from live runs ALREADY count 2x executions on looped layers naturally;
    `loop_weight` allows optional extra emphasis if desired.
    """
    raw = json.load(open(hist_path))
    exclude_layers = exclude_layers or set()
    candidates = []
    for k, v in raw.items():
        layer = int(k)
        if layer in exclude_layers:
            continue
        w = loop_weight if layer in LOOPED else 1.0
        h = v["hist"]
        for eid, cnt in enumerate(h):
            if cnt > 0:
                candidates.append((cnt * w, cnt, layer, eid))
    candidates.sort(reverse=True)
    picked: dict[int, list[int]] = {}
    counts: dict[int, int] = {}
    total = 0
    for score, cnt, layer, eid in candidates:
        if total >= max_experts:
            break
        if counts.get(layer, 0) >= max_per_layer:
            continue
        picked.setdefault(layer, []).append(eid)
        counts[layer] = counts.get(layer, 0) + 1
        total += 1
    layers_out = {str(l): {"warm": sorted(eids)} for l, eids in sorted(picked.items()) if len(eids) >= min_per_layer}
    return {
        "meta": {
            "source_hist": os.path.basename(hist_path),
            "total_warm_experts": sum(len(v["warm"]) for v in layers_out.values()),
            "num_layers": len(layers_out),
            "exclude_layers": sorted(exclude_layers),
        },
        "layers": layers_out,
    }


def make_uniform_warm_rowmap(experts_per_layer: int, target_layers: list[int]) -> dict:
    """Deterministic uncalibrated warm rowmap (for first smoke test before histogram capture)."""
    layers_out = {str(l): {"warm": list(range(experts_per_layer))} for l in sorted(target_layers)}
    return {
        "meta": {
            "source_hist": "uncalibrated_initial",
            "total_warm_experts": len(target_layers) * experts_per_layer,
            "num_layers": len(target_layers),
        },
        "layers": layers_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("slots")
    p1.add_argument("--total", type=int, required=True)
    p1.add_argument("--loop-slots", type=int, required=True)
    p1.add_argument("--min-outer", type=int, default=64)
    p1.add_argument("--out", required=True)

    p2 = sub.add_parser("warm-hist")
    p2.add_argument("--hist", required=True)
    p2.add_argument("--max-experts", type=int, default=3840)
    p2.add_argument("--exclude-looped", action="store_true")
    p2.add_argument("--max-per-layer", type=int, default=192)
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("warm-uniform")
    p3.add_argument("--per-layer", type=int, default=80)
    p3.add_argument("--exclude-looped", action="store_true")
    p3.add_argument("--out", required=True)

    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.cmd == "slots":
        per_layer = make_loop_weighted_slots(args.total, args.loop_slots, args.min_outer)
        payload = {"total_slots": sum(per_layer.values()), "per_layer": per_layer}
        json.dump(payload, open(args.out, "w"), indent=2)
        print(f"wrote slotmap: total={payload['total_slots']} loop={per_layer['26']} outer_min={min(per_layer.values())} -> {args.out}")
    elif args.cmd == "warm-hist":
        excl = set(LOOPED) if args.exclude_looped else set()
        payload = make_warm_rowmap_from_hist(args.hist, args.max_experts, exclude_layers=excl, max_per_layer=args.max_per_layer)
        json.dump(payload, open(args.out, "w"), indent=2)
        print(f"wrote warm rowmap: {payload['meta']} -> {args.out}")
    elif args.cmd == "warm-uniform":
        target = (PRELUDE + CODA) if args.exclude_looped else ALL_MOE
        payload = make_uniform_warm_rowmap(args.per_layer, target)
        json.dump(payload, open(args.out, "w"), indent=2)
        print(f"wrote uniform warm rowmap: {payload['meta']} -> {args.out}")


if __name__ == "__main__":
    main()
