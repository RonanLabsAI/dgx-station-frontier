# Copyright 2026 RonanLabs. Licensed under the Apache License 2.0.
"""SGLang FusedMoE hook for local RTX PRO 6000 parallel expert sidecar (1-Station or 2-Station EP2).

In GLM-5.4 (GlmLoopForConditionalGeneration), SGLang creates 106 logical decoder slots (0..105):
  - 0..25:  prelude (physical 0..25; MoE is 3..25)
  - 26..53: loop cycle 0 (physical 26..53)
  - 54..81: loop cycle 1 (parameter-aliased to physical 26..53)
  - 82..105: coda (physical 54..77)

When SGLANG_ROUTEB_WARM=<rowmap.json> is set, this hook patches FusedMoE.forward_impl so that for
standard TopKOutput batches with T <= SGLANG_ROUTEB_MAX_T:
  1. Maps logical layer_id -> physical layer id (handling loop cycle 1 aliasing).
  2. Looks up this EP rank's warm experts in `lut[topk_ids]` -> local wire index on the RTX PRO 6000.
  3. Sends warm routes via shared-memory PeerTierV4 to the local RTX PRO 6000 sidecar (async device kernel).
  4. Replaces warm expert ids in `topk_ids` with a sentinel expert id outside this EP rank's range so the
     local GB300 skips them while computing the remaining local experts in parallel.
  5. Waits for the RTX PRO 6000 sidecar and adds its partial output into `final_hidden_states` right before
     the TP/EP all-reduce.

All operations are device-side and fixed-shape per T -> fully CUDA-graph capturable.
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROWMAP = os.environ.get("SGLANG_ROUTEB_WARM", "")
MIN_T = int(os.environ.get("SGLANG_ROUTEB_MIN_T", "1"))
MAX_T = int(os.environ.get("SGLANG_ROUTEB_MAX_T", "32"))
CHECKS = int(os.environ.get("SGLANG_ROUTEB_CHECK", "2"))
_log = lambda m: sys.stderr.write(f"SGLANG_ROUTEB {m}\n")

_peer = None
_warm_by_rank = None
_stats = {"checks": 0, "min_cos": 1.0}


def logical_to_physical_layer(layer_id: int, prelude: int = 26, loop_len: int = 28, cycles: int = 2) -> int:
    """Map SGLang logical slot index (0..105) -> GLM-5.4 physical checkpoint layer id (0..77)."""
    if layer_id < prelude:
        return layer_id
    loop_total = loop_len * cycles
    if layer_id < prelude + loop_total:
        return prelude + ((layer_id - prelude) % loop_len)
    return prelude + loop_len + (layer_id - prelude - loop_total)


def _get_peer_and_warm(ep_rank: int, ep_size: int, n_experts: int, device: torch.device):
    global _peer, _warm_by_rank
    if _peer is None:
        import peer_tier_v4 as pt
        raw = pt.load_rowmap(ROWMAP)
        n_local = n_experts // ep_size
        warm = pt.rank_warm(raw, ep_rank, n_local)
        p = pt.PeerTierV4(device)
        ok, h, _ = p.serving()
        if not ok:
            raise RuntimeError("SGLANG_ROUTEB: RTX 6000 sidecar not serving")
        want = pt.warm_hash(warm)
        if h != want:
            raise RuntimeError(f"SGLANG_ROUTEB: sidecar rowmap hash {h:#x} != worker {want:#x} (ep_rank={ep_rank})")
        _peer = p
        _warm_by_rank = warm
        _log(f"attached sidecar ep_rank={ep_rank}/{ep_size}: {len(warm)} physical layers, {sum(len(v) for v in warm.values())} warm experts")
    return _peer, _warm_by_rank


class _LayerState:
    def __init__(self, phys_layer: int, warm_ids: list[int], ep_rank: int, ep_size: int, E: int, routed_scaling: float, device: torch.device):
        self.phys_layer = phys_layer
        self.E = E
        self.routed_scaling = routed_scaling
        # Sentinel expert id ignored by this EP rank's local kernel:
        # for EP2, rank 0 owns [0..127] so 255 is non-local; rank 1 owns [128..255] so 0 is non-local.
        # for EP1, use E (non-local when num_experts > E or weight=0 fallback).
        if ep_size > 1:
            self.sentinel = (E - 1) if ep_rank == 0 else 0
            self.zero_weight_on_mask = False
        else:
            self.sentinel = 0
            self.zero_weight_on_mask = True
        lut = torch.full((E + 1,), -1, dtype=torch.int32)
        for i, e in enumerate(warm_ids):
            lut[e] = i
        self.lut = lut.to(device)
        self.checks_left = CHECKS


def install():
    if not ROWMAP:
        return
    import sglang.srt.layers.moe.fused_moe_triton.layer as moe_layer
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    orig_forward_impl = moe_layer.FusedMoE.forward_impl

    def _get_state(self, x):
        st = getattr(self, "_sglang_routeb", None)
        if st is not None:
            return st
        phys = logical_to_physical_layer(int(self.layer_id))
        ep_rank = int(getattr(self, "moe_ep_rank", 0))
        ep_size = int(getattr(self, "moe_ep_size", 1))
        E = int(getattr(self, "num_experts", 256))
        peer, warm = _get_peer_and_warm(ep_rank, ep_size, E, x.device)
        wids = warm.get(phys)
        if not wids:
            self._sglang_routeb = False
            return False
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"SGLANG_ROUTEB: layer {self.layer_id} (phys {phys}) first seen during graph capture")
        rs = float(getattr(self, "routed_scaling_factor", 1.0) or 1.0)
        self._sglang_routeb = _LayerState(phys, wids, ep_rank, ep_size, E, rs, x.device)
        return self._sglang_routeb

    def forward_impl(self, hidden_states, topk_output, pre_quant_input=None):
        T = hidden_states.shape[0]
        if T <= 0 or not isinstance(topk_output, StandardTopKOutput):
            return orig_forward_impl(self, hidden_states, topk_output, pre_quant_input=pre_quant_input)
        st = getattr(self, "_sglang_routeb", None)
        if st is None and not torch.cuda.is_current_stream_capturing():
            st = _get_state(self, hidden_states)
        if T < MIN_T or T > MAX_T:
            return orig_forward_impl(self, hidden_states, topk_output, pre_quant_input=pre_quant_input)
        if st is None:
            st = _get_state(self, hidden_states)
        if not st:
            return orig_forward_impl(self, hidden_states, topk_output, pre_quant_input=pre_quant_input)

        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        wid = st.lut[topk_ids.clamp(0, st.E).long()]
        is_warm = wid >= 0
        # Send BF16 activations + local warm expert ids + weights (note: topk_weights in SGLang already has routed_scaling_factor if router applied it)
        has, pos, rows = _peer.send(hidden_states, wid, topk_weights.float(), st.phys_layer)

        masked_ids = torch.where(is_warm, torch.full_like(topk_ids, st.sentinel), topk_ids)
        masked_weights = torch.where(is_warm, torch.zeros_like(topk_weights), topk_weights) if st.zero_weight_on_mask else topk_weights
        masked_topk = StandardTopKOutput(
            topk_weights=masked_weights,
            topk_ids=masked_ids,
            router_logits=topk_output.router_logits,
        )

        # Run local GB300 experts WITHOUT all-reduce yet, then add RTX 6000 partial output, then all-reduce once!
        orig_reduce = self.reduce_results
        self.reduce_results = False
        try:
            y = orig_forward_impl(self, hidden_states, masked_topk, pre_quant_input=pre_quant_input)
        finally:
            self.reduce_results = orig_reduce

        _peer.finish(y, has, pos, rows)

        if st.checks_left > 0 and not torch.cuda.is_current_stream_capturing():
            st.checks_left -= 1
            self.reduce_results = False
            try:
                ref = orig_forward_impl(self, hidden_states, topk_output, pre_quant_input=pre_quant_input)
            finally:
                self.reduce_results = orig_reduce
            a, b = y.float().flatten(), ref.float().flatten()
            cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0)) if b.norm() > 0 else 1.0
            _stats["checks"] += 1
            _stats["min_cos"] = min(_stats["min_cos"], cos)
            _log(f"CHECK slot={self.layer_id} phys={st.phys_layer} T={T} warm={int(is_warm.sum())} cos={cos:.6f} min={_stats['min_cos']:.6f}")

        if self.reduce_results and (self.moe_tp_size > 1 or self.moe_ep_size > 1):
            y = moe_layer.tensor_model_parallel_all_reduce(y)
        return y

    moe_layer.FusedMoE.forward_impl = forward_impl
    # Force Glm5NextMoE to use forward_impl (instead of forward_deferred_finalize) so decode/verify CUDA graphs
    # dispatch warm experts to the local RTX PRO 6000 sidecar in parallel with the GB300.
    moe_layer.FusedMoE.supports_routed_deferred_finalize = property(lambda self: False, lambda self, v: None)
    _log(f"patched FusedMoE.forward_impl + disabled routed deferred finalize (min_T={MIN_T}, max_T={MAX_T}, rowmap={ROWMAP})")
