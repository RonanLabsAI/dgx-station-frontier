# Copyright 2026 RonanLabs. Licensed under the Apache License 2.0.
# Route B warm tier for GLM-5.3 on one DGX Station: the RTX PRO 6000 computes a fixed "warm" set of routed experts per
# MoE layer during decode, in parallel with the GB300, which runs every other route through J-M's HBM slot cache
# (all experts pinned in Grace). Pattern and protocol from the E3 sidecar kit (hy4-sidecar/hook/e3_hook.py, derived
# from Jason Cook's Apache-2.0 code; see NOTICE-hy4-sidecar).
"""Patches RoutedExperts.forward_modular (the seam J-M's ffi runner calls). Per hooked layer, for T <= ROUTEB_MAX_T
tokens (decode / MTP verify; prefill stays on the GB300's UVA bypass path):

1. wid = lut[topk_ids]: the route's local index on the 6000, or -1;
2. peer.send(x, wid, topk_weights): pack tokens with a warm route into the shared buffer and publish (device kernels);
3. warm routes get expert id E (the sentinel): the slot cache neither copies nor computes them (slot_cache_hook.py);
4. the GB300 computes the rest; peer.finish() spins until the 6000 answered and adds its rows to the routed sum.

The routed sum is returned before the runner applies routed_scaling_factor, so the 6000's contribution is scaled with
the GB300's. Everything is device-side and fixed-shape per T, so vLLM's CUDA graphs capture it.

Env: ROUTEB_WARM=<rowmap.json> {"layers": {"<layer>": {"warm": [expert ids]}}}; E3_CONFIG=/model/config.json;
ROUTEB_MAX_T (default 16 = SLOT_CACHE_BYPASS_TOKENS); ROUTEB_CHECK=<n> eager cosine checks per layer (default 2).
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROWMAP = os.environ.get("ROUTEB_WARM", "")
MAX_T = int(os.environ.get("ROUTEB_MAX_T", os.environ.get("SLOT_CACHE_BYPASS_TOKENS", "16")))
CHECKS = int(os.environ.get("ROUTEB_CHECK", "2"))
TRACE = os.environ.get("ROUTEB_TRACE", "0") == "1"   # debug (eager only): per-layer hashes of x, ids, weights, outputs
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts")
_log = lambda m: sys.stderr.write(f"ROUTEB {m}\n")

_peer = None
_warm = None
_orig = {}
_stats = {"checks": 0, "min_cos": 1.0}


def _load():
    global _warm
    if _warm is None:
        with open(ROWMAP) as f:
            raw = json.load(f)
        _warm = {int(k): sorted(int(e) for e in v.get("warm", [])) for k, v in raw["layers"].items() if v.get("warm")}
    return _warm


def _get_peer(device):
    global _peer
    if _peer is None:
        import peer_tier_v4 as pt
        p = pt.PeerTierV4(device)
        ok, h, _ = p.serving()
        if not ok:
            raise RuntimeError("ROUTEB: RTX 6000 sidecar not serving (start it before the GB300 server)")
        want = pt.warm_hash({k: v for k, v in _load().items()})
        if h != want:
            raise RuntimeError(f"ROUTEB: sidecar rowmap hash {h:#x} != worker {want:#x}")
        _peer = p
        _log(f"peer tier attached: {len(_warm)} layers, {sum(len(v) for v in _warm.values())} warm experts")
    return _peer


class _State:
    def __init__(self, idx, warm, E, device):
        self.idx = idx
        self.warm = warm
        self.E = E
        lut = torch.full((E + 1,), -1, dtype=torch.int32)
        for i, e in enumerate(warm):
            lut[e] = i
        self.lut = lut.to(device)
        self.checks_left = CHECKS


def _logical_to_phys_layer(lid: int) -> int:
    if lid >= 82:
        return lid - 28
    if lid >= 54:
        return 26 + ((lid - 54) % 28)
    return lid


def _state(layer, x):
    st = getattr(layer, "_routeb", None)
    if st is not None:
        return st
    m = _LAYER.search(getattr(layer, "layer_name", "") or "")
    phys = _logical_to_phys_layer(int(m.group(1))) if m else None
    warm = _load().get(phys) if phys is not None else None
    if not warm:
        layer._routeb = False
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"ROUTEB: layer {m.group(1)} (phys {phys}) first seen during CUDA graph capture")
    E = int(getattr(layer, "global_num_experts", 0) or layer.w13_weight.shape[0])
    _get_peer(x.device)
    layer._routeb = _State(phys, warm, E, x.device)
    return layer._routeb


def _forward_modular(self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
    orig = _orig["forward_modular"]
    T = x.shape[0]
    st = _state(self, x) if T > 0 else False
    if not st or T > MAX_T:
        return orig(self, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
    peer = _peer
    safe_ids = torch.where((topk_ids >= 0) & (topk_ids < st.E), topk_ids, torch.full_like(topk_ids, st.E))
    wid = st.lut[safe_ids.long()]
    ids = torch.where(wid >= 0, torch.full_like(topk_ids, st.E), topk_ids)
    has, pos, rows = peer.send(x, wid, topk_weights.float(), st.idx)
    y = orig(self, x, topk_weights, ids, shared_experts, shared_experts_input)
    trace = TRACE and not torch.cuda.is_current_stream_capturing()
    if trace:
        y_pre = y.clone()
    peer.finish(y, has, pos, rows)
    if trace:
        h = lambda z: int(z.contiguous().view(torch.int16).to(torch.int64).mul(torch.arange(1, z.numel() + 1, device=z.device).view(z.shape) % 1000003).sum())
        _log(f"TRACE layer {st.idx} T={T} x={h(x)} ids={h(topk_ids.to(torch.int16))} w={h(topk_weights.to(torch.bfloat16))} "
             f"y_gb300={h(y_pre)} y={h(y)}")
    if st.checks_left > 0 and not torch.cuda.is_current_stream_capturing():
        st.checks_left -= 1
        ref = orig(self, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        a, b = y.float().flatten(), ref.float().flatten()
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0)) if b.norm() > 0 else 1.0
        nwarm = int((wid >= 0).sum())
        _stats["checks"] += 1
        _stats["min_cos"] = min(_stats["min_cos"], cos)
        _log(f"CHECK layer {st.idx} T={T} warm_routes={nwarm} cos={cos:.6f} min_so_far={_stats['min_cos']:.6f}")
    return y


def install():
    if not ROWMAP:
        return
    target = "vllm.model_executor.layers.fused_moe.routed_experts"

    def patch(module):
        cls = module.RoutedExperts
        _orig["forward_modular"] = cls.forward_modular
        cls.forward_modular = _forward_modular
        _log(f"forward_modular patched (max T {MAX_T}, rowmap {ROWMAP})")

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target_=None):
            if name != target:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(mod, _o=orig_exec):
                _o(mod)
                patch(mod)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
    _log("installed")
