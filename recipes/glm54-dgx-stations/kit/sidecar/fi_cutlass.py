# Copyright 2026 RonanLabs. Licensed under the Apache License 2.0.
"""FlashInfer CUTLASS NVFP4 fused MoE as the route B sidecar kernel (E3_KERNEL=fi), instead of b12x.

Weights are the GLM-5.3 ModelOpt NVFP4 tensors as stored, prepared the way vLLM prepares them for its FLASHINFER_CUTLASS
backend (vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py, fused_moe/oracle/nvfp4.py,
experts/flashinfer_cutlass_moe.py): w13 = [w3; w1], swizzled FP8 block scales, a layer-shared activation scale (max
input_scale over the layer's 256 experts), alphas = weight_scale_2 * input scale.

Why: b12x's fast kernels add partial results with bf16 atomics (across experts and across intermediate-dimension tasks),
so the 6000's rows vary run to run. This path uses use_fused_finalize=False, so the top-k combination is a separate
fixed-order reduction, and no autotuner (fixed tactics, see E3_FI_TACTICS). Masked routes (id -1) use EP semantics: ep_size=2,
and an id >= n_local belongs to the other rank and is skipped.

E3_FI_TACTICS=<json> pins the CUTLASS tactics per row bucket ({"tactics": {"<bucket>": [gemm1, gemm2]}}, from
tests/tune_fi_tactics.py), so every boot runs the same kernel variants; a bucket without an entry uses the nearest
smaller tuned bucket. Unset: FlashInfer's default tactic.
"""
import json
import os

import torch
from flashinfer.fused_moe import cutlass_fused_moe
try:
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale
except ImportError:
    def swizzle_blockscale(scale: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch FP4 128x4 block-scale swizzle (matches vllm/flashinfer nvfp4 layout)."""
        orig_shape = scale.shape
        if scale.ndim == 3:
            E, M, K = scale.shape
            pad_m = (128 - M % 128) % 128
            pad_k = (4 - K % 4) % 4
            if pad_m or pad_k:
                scale = torch.nn.functional.pad(scale, (0, pad_k, 0, pad_m))
            M_p, K_p = scale.shape[1], scale.shape[2]
            s = scale.view(E, M_p // 128, 4, 32, K_p // 4, 4)
            s = s.permute(0, 1, 4, 3, 2, 5).contiguous()
            return s.view(E, M_p, K_p)
        M, K = scale.shape
        pad_m = (128 - M % 128) % 128
        pad_k = (4 - K % 4) % 4
        if pad_m or pad_k:
            scale = torch.nn.functional.pad(scale, (0, pad_k, 0, pad_m))
        M_p, K_p = scale.shape
        s = scale.view(M_p // 128, 4, 32, K_p // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
        return s.view(M_p, K_p)


def prepare_layer(tensor, G, layer, ids, dev):
    E = G.n_experts
    gw, uw, dw, gs, us_, ds, g13, g2 = [], [], [], [], [], [], [], []
    for e in ids:
        nm = G.expert_names(layer, e)
        gw.append(tensor(nm["w1"])); uw.append(tensor(nm["w3"])); dw.append(tensor(nm["w2"]))
        gs.append(tensor(nm["w1s"])); us_.append(tensor(nm["w3s"])); ds.append(tensor(nm["w2s"]))
        a, b = tensor(nm["w1g"]).float(), tensor(nm["w3g"]).float()
        if not torch.equal(a, b):
            raise ValueError(f"layer {layer} expert {e}: gate/up weight_scale_2 differ ({a} vs {b})")
        g13.append(a.reshape(())); g2.append(tensor(nm["w2g"]).float().reshape(()))
    a13 = torch.stack([tensor(G.expert_names(layer, e)["w1i"]).float().reshape(()) for e in range(E)]).max().to(dev)
    a2 = torch.stack([tensor(G.expert_names(layer, e)["w2i"]).float().reshape(()) for e in range(E)]).max().to(dev)
    st = lambda xs: torch.stack(xs).to(dev)
    n = len(ids)
    w13 = torch.cat([st(uw), st(gw)], dim=1).contiguous()
    s13 = swizzle_blockscale(torch.cat([st(us_), st(gs)], dim=1).view(torch.float8_e4m3fn).contiguous())
    w2 = st(dw).contiguous()
    s2 = swizzle_blockscale(st(ds).view(torch.float8_e4m3fn).contiguous())
    g13, g2 = st(g13), st(g2)
    scales = [(1.0 / a13).repeat(n).contiguous(), s13.view(torch.int32), (g13 * a13).contiguous(),
              (1.0 / a2).repeat(n).contiguous(), s2.view(torch.int32), (g2 * a2).contiguous()]
    return {"n": n, "w13": w13.view(torch.long), "w2": w2.view(torch.long), "scales": scales, "keep": (s13, s2)}


_TACTICS = None


def tactics_for(m):
    global _TACTICS
    if _TACTICS is None:
        path = os.environ.get("E3_FI_TACTICS", "")
        _TACTICS = {int(k): v for k, v in json.load(open(path))["tactics"].items()} if (path and path != "none") else {}
    keys = [b for b in sorted(_TACTICS) if b <= m]
    return list(_TACTICS[keys[-1]]) if keys else None


_FUSED_FINALIZE = os.environ.get("E3_FI_FUSED_FINALIZE", "0") == "1"


def run(d, x, tid, tw, out):
    """out[:m] = sum_k tw[r,k] * expert_{tid[r,k]}(x[r]); tid -1 = no route. Graph-capturable."""
    t = torch.where(tid >= 0, tid, torch.full_like(tid, d["n"]))
    w = torch.where(tid >= 0, tw, torch.zeros_like(tw))
    cutlass_fused_moe(input=x, token_selected_experts=t, token_final_scales=w, fc1_expert_weights=d["w13"],
                      fc2_expert_weights=d["w2"], output_dtype=torch.bfloat16, quant_scales=d["scales"], ep_size=2,
                      ep_rank=0, output=out, use_fused_finalize=_FUSED_FINALIZE, profile_ids=tactics_for(x.shape[0]))
