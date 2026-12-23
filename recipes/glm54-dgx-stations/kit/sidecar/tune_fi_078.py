#!/usr/bin/env python3
"""Auto-tune FlashInfer 0.7.8 CUTLASS NVFP4 MoE tactics on SM120 (RTX PRO 6000) for GLM-5.4 geometry."""
import argparse
import json
import os
import sys
import torch
from flashinfer.fused_moe import cutlass_fused_moe
from flashinfer.autotuner import AutoTuner, autotune

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fi_cutlass import swizzle_blockscale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-warm", type=int, default=80)
    ap.add_argument("--fused-finalize", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    H, I, K, n = 6144, 2048, 8, args.n_warm
    w13 = torch.zeros((n, 2 * I, H // 2), dtype=torch.uint8, device=dev).view(torch.long)
    w2 = torch.zeros((n, H, I // 2), dtype=torch.uint8, device=dev).view(torch.long)
    s13 = swizzle_blockscale(torch.ones((n, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=dev))
    s2 = swizzle_blockscale(torch.ones((n, H, I // 16), dtype=torch.float8_e4m3fn, device=dev))
    scales = [
        torch.ones(n, dtype=torch.float32, device=dev), s13.view(torch.int32),
        torch.ones(n, dtype=torch.float32, device=dev),
        torch.ones(n, dtype=torch.float32, device=dev), s2.view(torch.int32),
        torch.ones(n, dtype=torch.float32, device=dev),
    ]

    tactics = {}
    for m in (1, 2, 4, 8, 16, 32, 64):
        x = torch.randn((m, H), dtype=torch.bfloat16, device=dev)
        # Simulate realistic ~3 warm routes per token
        tid = torch.full((m, K), n, dtype=torch.int32, device=dev)
        tw = torch.zeros((m, K), dtype=torch.float32, device=dev)
        for r in range(m):
            for j in range(3):
                tid[r, j] = (r * 3 + j) % n
                tw[r, j] = 0.25
        out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)

        # Measure default
        for _ in range(5):
            cutlass_fused_moe(
                input=x, token_selected_experts=tid, token_final_scales=tw,
                fc1_expert_weights=w13, fc2_expert_weights=w2,
                output_dtype=torch.bfloat16, quant_scales=scales,
                ep_size=2, ep_rank=0, output=out, use_fused_finalize=args.fused_finalize,
            )
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(30):
            cutlass_fused_moe(
                input=x, token_selected_experts=tid, token_final_scales=tw,
                fc1_expert_weights=w13, fc2_expert_weights=w2,
                output_dtype=torch.bfloat16, quant_scales=scales,
                ep_size=2, ep_rank=0, output=out, use_fused_finalize=args.fused_finalize,
            )
        t1.record(); torch.cuda.synchronize()
        default_us = t0.elapsed_time(t1) * 1000.0 / 30.0

        # Autotune
        AutoTuner.get().clear_cache()
        with autotune(True):
            cutlass_fused_moe(
                input=x, token_selected_experts=tid, token_final_scales=tw,
                fc1_expert_weights=w13, fc2_expert_weights=w2,
                output_dtype=torch.bfloat16, quant_scales=scales,
                ep_size=2, ep_rank=0, output=out, use_fused_finalize=args.fused_finalize,
            )
        torch.cuda.synchronize()
        cache = AutoTuner.get().profiling_cache
        chosen = None
        for k, v in cache.items():
            # v is (runner_id, tactic) or similar
            if isinstance(v, tuple) and len(v) >= 2:
                chosen = v[1]
        # Measure tuned
        t0.record()
        for _ in range(30):
            cutlass_fused_moe(
                input=x, token_selected_experts=tid, token_final_scales=tw,
                fc1_expert_weights=w13, fc2_expert_weights=w2,
                output_dtype=torch.bfloat16, quant_scales=scales,
                ep_size=2, ep_rank=0, output=out, use_fused_finalize=args.fused_finalize,
            )
        t1.record(); torch.cuda.synchronize()
        tuned_us = t0.elapsed_time(t1) * 1000.0 / 30.0
        print(f"m={m:3d}: default={default_us:6.1f} us -> tuned={tuned_us:6.1f} us  chosen={chosen}", flush=True)
        if isinstance(chosen, (list, tuple)) and len(chosen) == 2:
            tactics[str(m)] = [int(chosen[0]), int(chosen[1])]
        elif chosen is not None:
            tactics[str(m)] = chosen

    json.dump({"n_warm": n, "fused_finalize": args.fused_finalize, "tactics": tactics}, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}: {tactics}", flush=True)


if __name__ == "__main__":
    main()
