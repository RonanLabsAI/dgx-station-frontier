# Route B fork of J-M Recipes' slot_cache_hook.py (MIT, github.com/J-M-Recipes/recipes @ 185c8f5,
# recipes/dgx-station-gb300/glm-5.3-nvfp4-uva-slot-cache/patches/slot_cache_hook.py). Modifications (fitdown, 2026-11-29):
#   - expert id E (one past the last real expert) is a "computed on the RTX PRO 6000" sentinel: the bookkeeping
#     kernel treats it as neither hit nor miss and gives it slot id S; the routed kernel runs with num_experts=S+16,
#     so slot S is a non-local expert and its route is dropped (bit-exact vs weight 0, routeb/tests/gpu_sentinel_skip.py)
#   - per-miss atomic counting plus a per-(layer, expert) miss histogram (the original nmiss accumulation undercounted
#     ~2.5x against Nsight copy durations); dumped to /wcap/miss-hist-<n>.json when /wcap/DUMP_HIST appears
# tensors as backing, expert->slot / slot->expert maps + LRU clock on device, a fused Triton bookkeeping kernel,
# a masked Triton row copy for misses, then ONE trtllm_fp4_block_scale_routed_moe launch over the slot tensors.
# Fixed shapes, no host sync -> CUDA-graph capturable. Bypass to plain UVA when M*K > S (prefill).
import os, sys, sys
from collections.abc import Mapping
from dataclasses import dataclass
try:
    import torch
except ImportError:  # CPU-only local tests may import registry helpers without CUDA/Torch.
    torch = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slot_cache_stats import summarize_window
from slot_cache_profile_control import handle_command as handle_profile_command

S_SLOTS = int(os.environ.get("SLOT_CACHE", "0"))
BYPASS_ABOVE = int(os.environ.get("SLOT_CACHE_BYPASS_TOKENS", "16"))   # M > this -> bypass (prefill)
_PER_LAYER = {}
if os.environ.get("SLOT_CACHE_PER_LAYER"):
    import json as _json, re as _re
    _PER_LAYER = {int(k): int(v) for k, v in _json.load(open(os.environ["SLOT_CACHE_PER_LAYER"]))["per_layer"].items()}

def _parse_layer_spec(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out

# Layers kept 100% native in HBM (skipped by UVA offloader -> zero slot-cache overhead, e.g. "26-53" for GLM-5.4 looped core).
_NATIVE_LAYERS = _parse_layer_spec(os.environ.get("SLOT_CACHE_NATIVE_LAYERS", ""))
_DEDUP_BYPASS = os.environ.get("SLOT_CACHE_DEDUP_BYPASS", "1") == "1"
_COPY_BLOCK = int(os.environ.get("SLOT_CACHE_COPY_BLOCK", "2048"))
_FUSE_COPY = os.environ.get("SLOT_CACHE_FUSE_COPY", "0") == "1"
_MAX_ROUTES_MULT = float(os.environ.get("SLOT_CACHE_MAX_ROUTES_MULT", "1.0"))
def _logical_to_phys_layer(lid: int) -> int:
    """Map vLLM glm_loop logical slot index (0..105) -> physical checkpoint layer ID (0..77)."""
    if lid >= 82:
        return lid - 28
    if lid >= 54:
        return 26 + ((lid - 54) % 28)
    return lid

def _s_for(name):
    """per-layer slot count from SLOT_CACHE_PER_LAYER json ({"per_layer": {"3": 192, ...}}), else uniform S_SLOTS."""
    if not _PER_LAYER: return S_SLOTS
    import re
    m = re.search(r"layers\.(\d+)\.", name)
    return _PER_LAYER.get(_logical_to_phys_layer(int(m.group(1))), S_SLOTS) if m else S_SLOTS
_LOG = lambda m: sys.stderr.write(f"SLOT_CACHE {m}\n")
BIG = 1 << 62

_registry = {}      # id(w13_param.data_ptr) -> LayerCache
_COUNTER_COLUMNS = ("misses", "routes", "steps")
_COUNTER_ATTRS = {"misses": "misses", "routes": "routes", "steps": "step"}
_LAYER_ID_RE = __import__("re").compile(r"(?:^|\.)layers\.(\d+)\.")
_FIRST_EXPERT_LAYER = 3


@dataclass
class SlotCacheDeviceSnapshot:
    trace_id: str
    layer_ids: list[int]
    counters_device: object
    provenance: dict[str, object]
    metadata: dict[str, object]


def _layer_id_from_name(name: str) -> int:
    m = _LAYER_ID_RE.search(name)
    if m is None:
        raise ValueError(f"noncanonical slot-cache layer name: {name!r}")
    return _logical_to_phys_layer(int(m.group(1)))


def _canonical_registry(expected_layers: int = 75) -> list[tuple[int, object]] | None:
    if len(_registry) != expected_layers:
        return None
    rows = []
    seen = set()
    for lc in list(_registry.values()):
        try:
            layer_id = _layer_id_from_name(lc.name)
        except Exception:
            return None
        if layer_id in seen:
            return None
        seen.add(layer_id)
        rows.append((layer_id, lc))
    if seen != set(range(_FIRST_EXPERT_LAYER, _FIRST_EXPERT_LAYER + expected_layers)):
        return None
    return sorted(rows, key=lambda pair: pair[0])


def slot_cache_registry_ready(expected_layers: int = 75) -> bool:
    return _canonical_registry(expected_layers) is not None


def slot_cache_layer_keys() -> list[str]:
    rows = []
    for lc in list(_registry.values()):
        rows.append(str(_layer_id_from_name(lc.name)))
    return sorted(rows, key=int)


def _copy_scalar(dst, src):
    # Real torch scalar tensors use copy_; CPU fake tensors in tests expose
    # clone_value() and list-backed rows. Do not call item()/cpu()/tolist().
    if hasattr(dst, "copy_"):
        return dst.copy_(src)
    if hasattr(src, "clone_value"):
        return src.clone_value()
    if hasattr(src, "clone"):
        return src.clone()
    return src


def slot_cache_snapshot_device(*, trace_id: str, provenance: Mapping[str, object], metadata: Mapping[str, object], expected_layers: int = 75) -> SlotCacheDeviceSnapshot | None:
    rows = _canonical_registry(expected_layers)
    if rows is None:
        if dict(metadata).get("diagnostic"):
            diagnostic = dict(metadata)
            diagnostic.update({"valid_for_campaign": False, "reason": "not_all75"})
            return SlotCacheDeviceSnapshot(trace_id, [], [], dict(provenance), diagnostic)
        return None
    first_lc = rows[0][1]
    dev = getattr(getattr(first_lc, "misses", None), "device", None)
    if torch is None:
        counters = [[0, 0, 0] for _ in range(expected_layers)]
    else:
        counters = torch.empty((expected_layers, len(_COUNTER_COLUMNS)), dtype=torch.int64, device=dev)
    layer_ids = []
    for idx, (layer_id, lc) in enumerate(rows):
        layer_ids.append(layer_id)
        for col, field in enumerate(_COUNTER_COLUMNS):
            value = _copy_scalar(counters[idx][col] if isinstance(counters[idx], list) else counters[idx, col], getattr(lc, _COUNTER_ATTRS[field]))
            if isinstance(counters[idx], list):
                counters[idx][col] = value
    return SlotCacheDeviceSnapshot(trace_id, layer_ids, counters, dict(provenance), dict(metadata))


_CAP_N = int(os.environ.get("SLOT_CACHE_CAPTURE", "0"))
_ROUTER = os.environ.get("SLOT_CACHE_ROUTER", "vllm")          # vllm | trt | ffi
if _ROUTER == "ffi":
    sys.path.insert(0, os.path.dirname(os.path.abspath(os.environ.get("SLOT_CACHE_HOOK", "/w/slot_cache_hook.py"))))
    import ffi_route as _ffi_route                                   # Monolithic routing pass via exported symbol (0/3041 vs Monolithic)
    _FFI_WS = {}
    def _ffi_ws(M, K, E, device):
        ws = _FFI_WS.get(M)
        if ws is None:
            ws = _FFI_WS[M] = _ffi_route.RouteWorkspace(M, K, E, device)
        return ws
_UNPACKED = os.environ.get("SLOT_CACHE_UNPACKED", "0") == "1"
_SCALAR_FUSE = os.environ.get("SLOT_CACHE_SCALAR_FUSE", "0") == "1"   # daily since 2026-09-14; one Triton launch for the 3 scalar slot copies   # pass (ids, fp32 weights) instead of packed bf16
_cap = {"n": 0, "w": False, "logits": None, "bias": None, "seen_capture": False}
_TRT_ROUTE = None
if os.environ.get("SLOT_CACHE_ROUTER", "") == "trt":
    from flashinfer.fused_moe.fused_routing_dsv3 import get_dsv3_fused_routing_module
    _TRT_ROUTE = get_dsv3_fused_routing_module()
_LOGIT_RING = int(os.environ.get("SLOT_CACHE_LOGIT_RING", "0"))   # >0: device ring of router logits for layer 3
_ring = {}
def _ring_push(layer_name, logits):
    if _LOGIT_RING <= 0 or not layer_name.endswith("layers.3.mlp.experts"): return
    r = _ring.get("buf")
    if r is None:
        if torch.cuda.is_current_stream_capturing(): return   # never allocate inside a capture
        _ring["buf"] = torch.zeros(_LOGIT_RING, logits.shape[1], dtype=torch.float32, device=logits.device)
        _ring["idx"] = torch.zeros((), dtype=torch.int64, device=logits.device)
        _ring["ids"] = torch.zeros(_LOGIT_RING, 8, dtype=torch.int32, device=logits.device)
        _ring["arange"] = torch.arange(4, device=logits.device)
        torch.cuda.synchronize()
        _LOG(f"LOGIT_RING allocated ring={_LOGIT_RING}")
        r = _ring["buf"]
    M = logits.shape[0]
    if M > 4: return
    # graph-safe: all device ops, fixed shapes per M
    i = _ring["idx"]
    pos = (i + _ring["arange"][:M]) % _LOGIT_RING
    r.index_copy_(0, pos, logits.float())
    _ring["_pending_ids_pos"] = pos
    i += M
def _ring_push_ids(layer_name, topk_ids):
    if _LOGIT_RING <= 0 or not layer_name.endswith("layers.3.mlp.experts"): return
    pos = _ring.pop("_pending_ids_pos", None)
    if pos is None or topk_ids.shape[0] > 4: return
    _ring["ids"].index_copy_(0, pos, topk_ids.to(torch.int32))
def _ring_dump():
    # sentinel-triggered only: a device sync from the stats thread during graph capture invalidates the capture
    if _LOGIT_RING <= 0 or "buf" not in _ring or not os.path.exists("/wcap/DUMP_RING") or _ring.get("dumped"): return
    _ring["dumped"] = True
    os.makedirs("/wcap", exist_ok=True)
    n = int(_ring["idx"].item())
    torch.save({"logits": _ring["buf"].cpu(), "ids": _ring["ids"].cpu(), "n": n, "ring": _LOGIT_RING}, "/wcap/L3_logit_ring.pt")
    _LOG(f"LOGIT_RING dumped: {n} pushes, ring={_LOGIT_RING}")

def _capture_l3(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, a1q_scale):
    if _CAP_N <= 0 or _cap["n"] >= _CAP_N: return
    name = getattr(self, "_cap_layer_name", "")
    if not name.endswith("layers.3.mlp.experts"): return
    M = hidden_states.shape[0]
    if M > int(os.environ.get("SLOT_CACHE_CAPTURE_MAXM", "4")) or M < int(os.environ.get("SLOT_CACHE_CAPTURE_MINM", "0")): return
    if torch.cuda.is_current_stream_capturing():
        _cap["seen_capture"] = True; return   # torch.save copies to CPU: illegal during graph capture
    if not _cap["seen_capture"]: return       # before graph capture = profile/warmup dummies, not real tokens
    os.makedirs("/wcap", exist_ok=True)
    if not _cap["w"]:
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import activation_to_flashinfer_int
        qc = self.quant_config
        torch.save({"w13": w1.detach().clone(), "w2": w2.detach().clone(), "w13s": qc.w1_scale.detach().clone(), "w2s": qc.w2_scale.detach().clone(),
                    "g1c": self.g1_scale_c.detach().clone(), "g1a": qc.g1_alphas.detach().clone(), "g2a": qc.g2_alphas.detach().clone(),
                    "bias": _cap["bias"].detach().clone() if _cap["bias"] is not None else None,
                    "activation_int": activation_to_flashinfer_int(activation)}, "/wcap/L3_weights.pt")
        _cap["w"] = True; _LOG("CAPTURE weights saved")
    torch.save({"xq": hidden_states.detach().clone(), "xs": a1q_scale.detach().clone(), "topk_ids": topk_ids.detach().clone(),
                "topk_weights": topk_weights.detach().clone(), "logits": _cap["logits"].detach().clone() if _cap["logits"] is not None else None, "M": M},
               f"/wcap/{os.environ.get('SLOT_CACHE_CAPTURE_TAG','L3')}_{_cap['n']:04d}.pt")
    _cap["n"] += 1
    if _cap["n"] == _CAP_N: _LOG(f"CAPTURE done: {_CAP_N} decode steps for layer 3")
_stats_thread = None
_profile_thread = None
_PROFILE_CONTROL = os.environ.get("SLOT_CACHE_PROFILE_CONTROL", "")
_STATS_MODE = os.environ.get("SLOT_CACHE_STATS_MODE", "legacy")  # legacy | quiescent
_QUIESCENT_TELEMETRY_BLOCKED = (
    "quiescent snapshot telemetry requires an engine-owned safe point; "
    "background CUDA counter reads are disabled in this mode"
)

def _start_profile_control_thread():
    global _profile_thread
    if not _PROFILE_CONTROL or _profile_thread is not None:
        return
    import threading, time
    def run():
        state = "idle"; last = ""
        while True:
            time.sleep(0.05)
            try:
                try:
                    with open(_PROFILE_CONTROL) as f: command = f.read().strip()
                except FileNotFoundError:
                    continue
                if not command or command.startswith("ACK ") or command == last:
                    continue
                last = command
                state, ack = handle_profile_command(
                    command,
                    state=state,
                    start=lambda: torch.cuda.cudart().cudaProfilerStart(),
                    stop=lambda: torch.cuda.cudart().cudaProfilerStop(),
                )
                tmp = _PROFILE_CONTROL + ".tmp"
                with open(tmp, "w") as f: f.write(ack + "\n")
                os.replace(tmp, _PROFILE_CONTROL)
                _LOG(f"PROFILE_CONTROL {ack}")
            except Exception as e:
                _LOG(f"profile control error {e!r}")
                try:
                    tmp = _PROFILE_CONTROL + ".tmp"
                    with open(tmp, "w") as f: f.write(f"ERROR {type(e).__name__}: {e}\n")
                    os.replace(tmp, _PROFILE_CONTROL)
                except Exception:
                    pass
    _profile_thread = threading.Thread(target=run, daemon=True, name="slotcache-profile-control")
    _profile_thread.start()

def _start_stats_thread():
    global _stats_thread
    if _stats_thread is not None or os.environ.get("SLOT_CACHE_STATS_SEC", "20") == "0":
        return
    if _STATS_MODE == "quiescent":
        _LOG(_QUIESCENT_TELEMETRY_BLOCKED)
        return
    if _STATS_MODE != "legacy":
        raise ValueError(f"unknown SLOT_CACHE_STATS_MODE={_STATS_MODE!r}")
    import threading, time
    period = float(os.environ.get("SLOT_CACHE_STATS_SEC", "20"))
    def run():
        # Wait past CUDA graph capture before any GPU->CPU .item() sync on this background thread!
        time.sleep(150.0)
        last = {}
        while True:
            time.sleep(period)
            try:
                _ring_dump()
                _hist_dump()
                if len(_registry) < max(1, 70 - len(_NATIVE_LAYERS)): continue
                tot_m = tot_r = tot_s = 0; per = []
                for lc in list(_registry.values()):
                    m = int(lc.misses.item()); r = int(lc.routes.item()); st = int(lc.step.item())
                    pm, pr, ps = last.get(lc.name, (0, 0, 0)); last[lc.name] = (m, r, st)
                    dm, dr, ds = m - pm, r - pr, st - ps
                    summary = summarize_window(delta_misses=dm, delta_routes=dr, delta_steps=ds)
                    if summary is None: continue
                    per.append((lc.name, summary["hit_rate"]))
                    tot_m += dm; tot_r += dr; tot_s += ds
                total = summarize_window(delta_misses=tot_m, delta_routes=tot_r, delta_steps=tot_s)
                if total is not None and per:
                    per.sort(key=lambda x: x[1])
                    _LOG(f"STATS window {period:.0f}s: steps/layer={tot_s/len(per):.0f} "
                         f"misses/step/layer={total['misses_per_step']:.2f} "
                         f"routes/step/layer={total['routes_per_step']:.2f} HIT={total['hit_rate']:.3f} "
                         f"best={_layer_id_from_name(per[-1][0])}:{per[-1][1]:.2f} "
                         f"worst={_layer_id_from_name(per[0][0])}:{per[0][1]:.2f} "
                         f"median_layer_hit={per[len(per)//2][1]:.2f}")
            except Exception as e:
                _LOG(f"stats error {e!r}")
    _stats_thread = threading.Thread(target=run, daemon=True, name="slotcache-stats"); _stats_thread.start()
_stats = {"steps": 0}
_hist_state = {"mtime": None, "n": 0}
def _hist_dump():
    """On /wcap/DUMP_HIST (touch it again for a new snapshot): per-layer miss histogram, misses, routes, warm routes."""
    f = "/wcap/DUMP_HIST"
    if not os.path.exists(f): return
    m = os.path.getmtime(f)
    if m == _hist_state["mtime"]: return
    _hist_state["mtime"] = m
    import json as _j
    out = {}
    for lc in list(_registry.values()):
        out[str(_layer_id_from_name(lc.name))] = {"S": lc.S, "misses": int(lc.misses.item()), "routes": int(lc.routes.item()),
            "steps": int(lc.step.item()), "warm_routes": int(lc.warm_routes.item()), "hist": lc.hist[:lc.E].tolist()}
    p = f"/wcap/miss-hist-{_hist_state['n']}.json"; _hist_state["n"] += 1
    _j.dump(out, open(p, "w")); _LOG(f"HIST dumped {p} ({len(out)} layers)")


def _install_triton():
    import triton, triton.language as tl

    @triton.jit
    def fused_bookkeeping(ids_ptr, e2s_ptr, s2e_ptr, last_ptr, step_ptr,
                          src_out_ptr, dst_out_ptr, mask_out_ptr, slot_out_ptr,
                          miss_count_ptr, route_count_ptr, hist_ptr, warm_count_ptr,
                          N: tl.constexpr, S: tl.constexpr, E: tl.constexpr, SB: tl.constexpr):
        step = tl.load(step_ptr)
        soff = tl.arange(0, SB); smask = soff < S
        last = tl.load(last_ptr + soff, mask=smask, other=(1 << 62))
        for k in tl.static_range(N):
            e = tl.load(ids_ptr + k)
            valid_e = (e >= 0) & (e < E)
            e_safe = tl.where(valid_e, e, E)
            sl = tl.load(e2s_ptr + e_safe)
            last = tl.where((soff == sl) & (sl >= 0) & valid_e, (1 << 62), last)
        for k in tl.static_range(N):
            e = tl.load(ids_ptr + k)
            valid_e = (e >= 0) & (e < E)
            is_warm = ~valid_e
            e_safe = tl.where(valid_e, e, E)
            sl = tl.load(e2s_ptr + e_safe)
            is_miss = (sl < 0) & valid_e
            vmin = tl.min(last, 0)
            victim = tl.min(tl.where(last == vmin, soff, SB), 0)
            dst = tl.where(is_miss, victim, S)
            old_e = tl.load(s2e_ptr + dst)
            if is_miss:
                tl.store(e2s_ptr + old_e, -1)
                tl.store(e2s_ptr + e_safe, dst)
                tl.store(s2e_ptr + dst, e_safe)
                last = tl.where(soff == dst, (1 << 62), last)
                tl.atomic_add(miss_count_ptr, 1)
                tl.atomic_add(hist_ptr + e_safe, 1)
            if is_warm:
                tl.atomic_add(warm_count_ptr, 1)
            final = tl.where(is_miss, dst, tl.where(is_warm, S, sl))
            tl.store(src_out_ptr + k, tl.where(is_miss, e_safe, E))
            tl.store(dst_out_ptr + k, dst)
            tl.store(mask_out_ptr + k, is_miss.to(tl.int8))
            tl.store(slot_out_ptr + k, final)
            tl.store(last_ptr + final, step, mask=final < S)
        tl.store(step_ptr, step + 1)
        tl.atomic_add(route_count_ptr, N)

    @triton.jit
    def masked_scalar_copy3(a_src, a_dst, b_src, b_dst, c_src, c_dst, src_idx_ptr, dst_idx_ptr, mask_ptr, N: tl.constexpr, NB: tl.constexpr):
        # SLOT_CACHE_SCALAR_FUSE=1: one launch copies the 3 fp32 per-expert scalars expert->slot for each miss k
        # (replaces 3x torch index_put_ + 2x .long() per layer-step; measured +4.58% C1 on 2026-09-14, 20/20 greedy-identical).
        k = tl.arange(0, NB); inb = k < N
        miss = (tl.load(mask_ptr + k, mask=inb, other=0) != 0) & inb
        si = tl.load(src_idx_ptr + k, mask=inb, other=0); di = tl.load(dst_idx_ptr + k, mask=inb, other=0)
        tl.store(a_dst + di, tl.load(a_src + si, mask=miss, other=0.0), mask=miss)
        tl.store(b_dst + di, tl.load(b_src + si, mask=miss, other=0.0), mask=miss)
        tl.store(c_dst + di, tl.load(c_src + si, mask=miss, other=0.0), mask=miss)

    @triton.jit
    def masked_row_copy(src_ptr, dst_ptr, src_idx_ptr, dst_idx_ptr, mask_ptr, row_elems, BLOCK: tl.constexpr):
        k = tl.program_id(0); blk = tl.program_id(1)
        m = tl.load(mask_ptr + k)
        if m == 0:
            return
        s = tl.load(src_idx_ptr + k).to(tl.int64); d = tl.load(dst_idx_ptr + k).to(tl.int64)
        off = blk * BLOCK + tl.arange(0, BLOCK)
        valid = off < row_elems
        v = tl.load(src_ptr + s * row_elems + off, mask=valid, other=0)
        tl.store(dst_ptr + d * row_elems + off, v, mask=valid)

    @triton.jit
    def fused_miss_copy4(
        s0, d0, n0: tl.constexpr, b0: tl.constexpr,
        s1, d1, n1: tl.constexpr, b1: tl.constexpr,
        s2, d2, n2: tl.constexpr, b2: tl.constexpr,
        s3, d3, n3: tl.constexpr, b3: tl.constexpr,
        src_idx_ptr, dst_idx_ptr, mask_ptr, BLOCK: tl.constexpr,
    ):
        k = tl.program_id(0); blk = tl.program_id(1)
        m = tl.load(mask_ptr + k)
        if m == 0:
            return
        si = tl.load(src_idx_ptr + k).to(tl.int64)
        di = tl.load(dst_idx_ptr + k).to(tl.int64)
        if blk < b0:
            off = blk * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(s0 + si * n0 + off, mask=off < n0, other=0)
            tl.store(d0 + di * n0 + off, v, mask=off < n0)
        elif blk < b0 + b1:
            off = (blk - b0) * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(s1 + si * n1 + off, mask=off < n1, other=0)
            tl.store(d1 + di * n1 + off, v, mask=off < n1)
        elif blk < b0 + b1 + b2:
            off = (blk - b0 - b1) * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(s2 + si * n2 + off, mask=off < n2, other=0)
            tl.store(d2 + di * n2 + off, v, mask=off < n2)
        else:
            off = (blk - b0 - b1 - b2) * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(s3 + si * n3 + off, mask=off < n3, other=0)
            tl.store(d3 + di * n3 + off, v, mask=off < n3)

    return triton, fused_bookkeeping, masked_row_copy, masked_scalar_copy3, fused_miss_copy4


class LayerCache:
    def __init__(self, name, w13, w2, w13_scale, w2_scale, scalars, S):
        # w13/w2: UVA device views of pinned host [E, ...]; scales: [E, ...] on device; scalars: list of [E] fp32
        self.name = name; self.S = S; self.E = w13.shape[0]
        dev = w13_scale.device if w13_scale.is_cuda else torch.device("cuda")
        self.dev = dev
        self.host = {"w13": w13, "w2": w2}
        self.slots = {"w13": torch.empty((S,) + tuple(w13.shape[1:]), dtype=w13.dtype, device=dev),
                      "w2": torch.empty((S,) + tuple(w2.shape[1:]), dtype=w2.dtype, device=dev)}
        # scales + scalars are small and resident: keep [E] versions and gather into [S] slot views on each swap
        # Resident [E] block scales -> pinned host (UVA view), same trick as the weights. Frees ~0.6 GB/layer of
        # HBM; the bypass (prefill) path reads them over C2C, which is cheap (scales are 1/16 of weight bytes).
        # Requires the scale objects to be the layer's Parameters so the rebind is visible to quant_config.
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        self.res, self.res_slots, self._keep_host = {}, {}, []
        for k, v in (("w13_scale", w13_scale), ("w2_scale", w2_scale)):
            self.res_slots[k] = torch.empty((S,) + tuple(v.shape[1:]), dtype=v.dtype, device=dev)
            if isinstance(v, torch.nn.Parameter) and v.is_cuda and os.environ.get("SLOT_CACHE_SCALES_TO_HOST", "1") == "1":
                try:
                    import exact_pin as _ep; host = _ep.exact_pinned_like(v.detach().to("cpu"))
                except Exception:
                    host = v.detach().to("cpu").pin_memory()
                self._keep_host.append(host)
                v.data = get_accelerator_view_from_cpu_tensor(host)
                self.res[k] = v.data
            else:
                self.res[k] = v.data if isinstance(v, torch.nn.Parameter) else v
        self.scalars = [s for s in scalars]                      # list of [E] tensors (may be None)
        self.scalar_slots = [torch.zeros(S, dtype=s.dtype, device=dev) if s is not None else None for s in self.scalars]
        self.e2s = torch.full((self.E + 1,), -1, dtype=torch.int32, device=dev)
        self.s2e = torch.full((S + 1,), self.E, dtype=torch.int32, device=dev)
        self.last = torch.full((S,), -1, dtype=torch.int64, device=dev)
        self.step = torch.zeros((), dtype=torch.int64, device=dev)
        self.misses = torch.zeros((), dtype=torch.int64, device=dev)
        self.routes = torch.zeros((), dtype=torch.int64, device=dev)
        self.hist = torch.zeros((self.E + 1,), dtype=torch.int64, device=dev)   # misses per expert (route B warm set)
        self.warm_routes = torch.zeros((), dtype=torch.int64, device=dev)       # routes sent to the RTX 6000
        self.SB = 1
        while self.SB < S: self.SB *= 2
        self.rows = {k: (self._rows64(self.host[k]), self._rows64(self.slots[k])) for k in ("w13", "w2")}
        self.rows_res = {k: (self._rows64(self.res[k]), self._rows64(self.res_slots[k])) for k in self.res}
        # pad scalars with a sink row so hits scatter harmlessly
        self.scal_pad = [torch.cat([s, torch.zeros(1, dtype=s.dtype, device=dev)]) if s is not None else None for s in self.scalars]
        self.scal_slot_pad = [torch.zeros(S + 1, dtype=s.dtype, device=dev) if s is not None else None for s in self.scalars]
        self.scalar_slots = [p[:S] if p is not None else None for p in self.scal_slot_pad]
        self.scal3 = None
        if len(self.scal_pad) == 3 and all(p is not None and p.dtype == torch.float32 and p.is_contiguous() for p in self.scal_pad):
            self.scal3 = [(sp, ssp) for sp, ssp in zip(self.scal_pad, self.scal_slot_pad)]
        if _SCALAR_FUSE and self.scal3 is None:
            _LOG(f"scalar_fuse not applicable for {name}: dtypes={[None if p is None else str(p.dtype) for p in self.scal_pad]}")
        self.max_N = max(BYPASS_ABOVE, 32) * 8
        self._buf_src = torch.zeros(self.max_N, dtype=torch.int32, device=dev)
        self._buf_dst = torch.zeros(self.max_N, dtype=torch.int32, device=dev)
        self._buf_mask = torch.zeros(self.max_N, dtype=torch.int8, device=dev)
        self._buf_slot = torch.zeros(self.max_N, dtype=torch.int32, device=dev)
        self._fuse4 = None
        if _FUSE_COPY and "w13_scale" in self.rows_res and "w2_scale" in self.rows_res:
            s0, d0 = self.rows["w13"]; s1, d1 = self.rows["w2"]
            s2, d2 = self.rows_res["w13_scale"]; s3, d3 = self.rows_res["w2_scale"]
            n0, n1, n2, n3 = s0.shape[1], s1.shape[1], s2.shape[1], s3.shape[1]
            B = _COPY_BLOCK
            b0 = (n0 + B - 1) // B; b1 = (n1 + B - 1) // B
            b2 = (n2 + B - 1) // B; b3 = (n3 + B - 1) // B
            self._fuse4 = (s0, d0, n0, b0, s1, d1, n1, b1, s2, d2, n2, b2, s3, d3, n3, b3, b0 + b1 + b2 + b3)
        _prewarm_triton(self.S, self.E, self.SB, dev, self._fuse4)

    @staticmethod
    def _rows64(t):
        n = t.shape[0]
        flat = t.contiguous().view(torch.uint8) if t.element_size() == 1 else t.contiguous().view(torch.uint8)
        return flat.view(torch.int64).reshape(n, -1)

    def bufs_for(self, N):
        return dict(src=self._buf_src[:N], dst=self._buf_dst[:N], mask=self._buf_mask[:N], slot=self._buf_slot[:N])


_triton = None
_prewarmed_keys = set()
def _ensure_triton():
    global _triton
    if _triton is None:
        _triton = _install_triton()
    return _triton


def _prewarm_triton(S, E, SB, dev, fuse4=None):
    """Pre-compile Triton kernels outside CUDA graph capture for all decode M sizes so capture never JITs."""
    key = (S, E, SB, _COPY_BLOCK, bool(fuse4))
    if key in _prewarmed_keys or torch.cuda.is_current_stream_capturing():
        return
    _prewarmed_keys.add(key)
    triton, fused, mcopy, scopy3, fcopy4 = _ensure_triton()
    BLOCK = _COPY_BLOCK
    nw = 8 if BLOCK >= 4096 else 4
    e2s = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
    s2e = torch.full((S + 1,), E, dtype=torch.int32, device=dev)
    last = torch.full((S,), -1, dtype=torch.int64, device=dev)
    step = torch.zeros((), dtype=torch.int64, device=dev)
    mc = torch.zeros((), dtype=torch.int64, device=dev)
    rc = torch.zeros((), dtype=torch.int64, device=dev)
    hist = torch.zeros((E + 1,), dtype=torch.int64, device=dev)
    wc = torch.zeros((), dtype=torch.int64, device=dev)
    src_r = torch.zeros((E + 1, 64), dtype=torch.int64, device=dev)
    dst_r = torch.zeros((S + 1, 64), dtype=torch.int64, device=dev)
    sa = torch.zeros(E + 1, dtype=torch.float32, device=dev)
    da = torch.zeros(S + 1, dtype=torch.float32, device=dev)
    if fuse4 is not None:
        s0, d0, n0, b0, s1, d1, n1, b1, s2, d2, n2, b2, s3, d3, n3, b3, btot = fuse4
        so1 = torch.zeros(8, dtype=torch.int32, device=dev)
        do1 = torch.zeros(8, dtype=torch.int32, device=dev)
        mo1 = torch.zeros(8, dtype=torch.int8, device=dev)
        fcopy4[(8, btot)](s0, d0, n0, b0, s1, d1, n1, b1, s2, d2, n2, b2, s3, d3, n3, b3, so1, do1, mo1, BLOCK=BLOCK, num_warps=nw)
    else:
        so1 = torch.zeros(8, dtype=torch.int32, device=dev)
        do1 = torch.zeros(8, dtype=torch.int32, device=dev)
        mo1 = torch.zeros(8, dtype=torch.int8, device=dev)
        mcopy[(8, 1)](src_r, dst_r, so1, do1, mo1, 64, BLOCK=BLOCK, num_warps=nw)
    for M in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 32):
        N = M * 8
        if M > BYPASS_ABOVE or N > int(S * _MAX_ROUTES_MULT):
            continue
        ids = torch.full((N,), E, dtype=torch.int32, device=dev)
        so = torch.zeros(N, dtype=torch.int32, device=dev)
        do = torch.zeros(N, dtype=torch.int32, device=dev)
        mo = torch.zeros(N, dtype=torch.int8, device=dev)
        slo = torch.zeros(N, dtype=torch.int32, device=dev)
        fused[(1,)](ids, e2s, s2e, last, step, so, do, mo, slo, mc, rc, hist, wc, N=N, S=S, E=E, SB=SB)
        if _SCALAR_FUSE:
            scopy3[(1,)](sa, da, sa, da, sa, da, so, do, mo, N=N, NB=triton.next_power_of_2(N))
    torch.cuda.synchronize()
    _LOG(f"prewarmed Triton kernels for S={S} E={E} SB={SB} BLOCK={BLOCK} fuse4={bool(fuse4)} (up to M={BYPASS_ABOVE})")


def _cache_forward(lc, topk_ids, N):
    """topk_ids: int32 [N] flat global expert ids. Returns int32 [N] slot ids; performs misses."""
    triton, fused, mcopy, scopy3, fcopy4 = _ensure_triton()
    b = lc.bufs_for(N)
    fused[(1,)](topk_ids, lc.e2s, lc.s2e, lc.last, lc.step, b["src"], b["dst"], b["mask"], b["slot"], lc.misses, lc.routes,
                lc.hist, lc.warm_routes, N=N, S=lc.S, E=lc.E, SB=lc.SB)
    BLOCK = _COPY_BLOCK
    nw = 8 if BLOCK >= 4096 else 4
    if lc._fuse4 is not None:
        s0, d0, n0, b0, s1, d1, n1, b1, s2, d2, n2, b2, s3, d3, n3, b3, btot = lc._fuse4
        fcopy4[(N, btot)](s0, d0, n0, b0, s1, d1, n1, b1, s2, d2, n2, b2, s3, d3, n3, b3,
                          b["src"], b["dst"], b["mask"], BLOCK=BLOCK, num_warps=nw)
    else:
        for k in ("w13", "w2"):
            src, dst = lc.rows[k]; n = src.shape[1]
            mcopy[(N, triton.cdiv(n, BLOCK))](src, dst, b["src"], b["dst"], b["mask"], n, BLOCK=BLOCK, num_warps=nw)
        for k in lc.rows_res:
            src, dst = lc.rows_res[k]; n = src.shape[1]
            mcopy[(N, triton.cdiv(n, BLOCK))](src, dst, b["src"], b["dst"], b["mask"], n, BLOCK=BLOCK, num_warps=nw)
    if _SCALAR_FUSE and lc.scal3 is not None:
        a, bb, c = lc.scal3
        scopy3[(1,)](a[0], a[1], bb[0], bb[1], c[0], c[1], b["src"], b["dst"], b["mask"], N=N, NB=triton.next_power_of_2(N))
    else:
        for sp, ssp in zip(lc.scal_pad, lc.scal_slot_pad):
            if sp is not None:
                ssp.index_put_((b["dst"].long(),), sp[b["src"].long()])
    return b["slot"]


def install():
    if S_SLOTS <= 0:
        return
    import importlib.abc, importlib.util

    # ---- 1) force the Modular experts class (routing outside the kernel) ----
    def _patch_oracle(module):
        orig = module.backend_to_kernel_cls
        def backend_to_kernel_cls(backend):
            cls = orig(backend)
            if backend == module.NvFp4MoeBackend.FLASHINFER_TRTLLM:
                from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import TrtLlmNvFp4ExpertsModular
                _LOG("forcing TrtLlmNvFp4ExpertsModular")
                return [TrtLlmNvFp4ExpertsModular]
            return cls
        module.backend_to_kernel_cls = backend_to_kernel_cls

    # ---- 2) offloader: after UVA offload of a module, register its MoE weights with a slot cache ----
    def _patch_uva(module):
        cls = getattr(module, "UVAOffloader", None) or next(c for c in vars(module).values() if isinstance(c, type) and hasattr(c, "_maybe_offload_to_cpu"))
        orig = cls._maybe_offload_to_cpu
        def _maybe_offload_to_cpu(self, mod, *args, **kwargs):
            prefix = args[0] if args else kwargs.get("prefix", "")
            if _NATIVE_LAYERS:
                m = _LAYER_ID_RE.search(prefix or "")
                if m and _logical_to_phys_layer(int(m.group(1))) in _NATIVE_LAYERS:
                    _LOG(f"native HBM pin (skipping UVA offload) for {prefix}")
                    return mod
                # Also check direct submodule layer_name ONLY when prefix doesn't identify a different layer
                if not m:
                    lids = set()
                    for name, sub in mod.named_modules():
                        lname = getattr(sub, "layer_name", "") or name
                        mm = _LAYER_ID_RE.search(lname)
                        if mm:
                            lids.add(_logical_to_phys_layer(int(mm.group(1))))
                    if len(lids) == 1 and next(iter(lids)) in _NATIVE_LAYERS:
                        _LOG(f"native HBM pin (skipping UVA offload) for layer {next(iter(lids))}")
                        return mod
            r = orig(self, mod, *args, **kwargs)
            # find RoutedExperts submodules whose w13/w2 are now UVA views
            for name, sub in mod.named_modules():
                w13 = getattr(sub, "w13_weight", None); w2 = getattr(sub, "w2_weight", None)
                if w13 is None or w2 is None: continue
                if getattr(w13, "_vllm_is_uva_offloaded", False) and getattr(w2, "_vllm_is_uva_offloaded", False):
                    sub._slot_cache_pending = True
            return r
        cls._maybe_offload_to_cpu = _maybe_offload_to_cpu
        _LOG(f"uva offloader hook installed (native_layers={len(_NATIVE_LAYERS)})")

    # ---- 3) experts: after process_weights_after_loading (weights are in kernel format), build the cache;
    #         in _invoke_kernel, redirect cached layers through the slot path ----
    def _patch_experts(module):
        Mod = module.TrtLlmNvFp4ExpertsModular
        Base = module.TrtLlmNvFp4ExpertsBase
        orig_pwal = Base.process_weights_after_loading
        def process_weights_after_loading(self, layer):
            orig_pwal(self, layer)
            if getattr(layer, "_slot_cache_pending", False):
                # Weights are transient HBM copies inside device_loading_context here; the UVA re-offload happens
                # after we return. Defer the cache build to the first _invoke_kernel, where w1/w2 are final.
                qc = self.quant_config
                w1s = getattr(layer, "w13_weight_scale", qc.w1_scale); w2s = getattr(layer, "w2_weight_scale", qc.w2_scale)
                self._slot_cache_deferred = getattr(self, "_slot_cache_deferred", {})
                self._slot_cache_deferred[id(layer)] = (getattr(layer, "layer_name", "?"), w1s, w2s,
                                                       [self.g1_scale_c, qc.g1_alphas, qc.g2_alphas])
                layer._slot_cache_pending = False
                layer._slot_cache_layer = True
                self._cap_layer_name = getattr(layer, "layer_name", "?")
                _LOG(f"deferred cache for {getattr(layer, 'layer_name', '?')}")
        Base.process_weights_after_loading = process_weights_after_loading

        orig_invoke = Mod._invoke_kernel
        def _invoke_kernel(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, a1q_scale):
            _capture_l3(self, hidden_states, w1, w2, topk_weights, topk_ids, activation, a1q_scale)
            _ring_push_ids(getattr(self, "_cap_layer_name", ""), topk_ids)
            lc = _registry.get(w1.data_ptr())
            if lc is None and getattr(self, "_slot_cache_deferred", None):
                # first call for a deferred layer: w1/w2 are now the final UVA views. Match by scale identity.
                for key, (name, w1s, w2s, scalars) in list(self._slot_cache_deferred.items()):
                    if w1s.data.data_ptr() == self.quant_config.w1_scale.data_ptr():
                        if not w1.is_cuda or w1.device.type != "cuda":
                            break
                        lc = LayerCache(name, w1, w2, w1s, w2s, scalars, _s_for(name))
                        _registry[w1.data_ptr()] = lc
                        del self._slot_cache_deferred[key]
                        _LOG(f"cache built for {name}: S={lc.S} E={lc.E} slot bytes={sum(t.numel()*t.element_size() for t in lc.slots.values())/1e9:.2f} GB")
                        if len(_registry) >= max(1, 75 - len(_NATIVE_LAYERS)):
                            torch.cuda.empty_cache()
                            _start_stats_thread(); _start_profile_control_thread()
                        break
            M = hidden_states.shape[0]
            if lc is None or M > BYPASS_ABOVE or M * topk_ids.shape[1] > int(lc.S * _MAX_ROUTES_MULT):
                return orig_invoke(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, a1q_scale)
            N = M * topk_ids.shape[1]
            flat = topk_ids.reshape(-1).to(torch.int32)
            slot_ids = _cache_forward(lc, flat, N).view(topk_ids.shape)
            # swap quant_config views to the slot tensors for this call
            return _invoke_slot(self, orig_invoke, lc, output, hidden_states, topk_weights, slot_ids, activation, a1q_scale)
        Mod._invoke_kernel = _invoke_kernel
        if _UNPACKED:
            import vllm.model_executor.layers.fused_moe.utils as _u
            _orig_pack = _u.trtllm_moe_pack_topk_ids_weights
            module.trtllm_moe_pack_topk_ids_weights = lambda ids, w, block_size=1024: (ids.to(torch.int32).contiguous(), w.float().contiguous())
            _LOG("unpacked (ids, fp32 weights) enabled for uncached Modular path too")
        _LOG("experts hook installed")

    def _invoke_slot(self, orig_invoke, lc, output, hidden_states, topk_weights, slot_ids, activation, a1q_scale):
        # Mirror TrtLlmNvFp4ExpertsModular._invoke_kernel against slot tensors (vLLM GLM-5.4 / FlashInfer 0.7.6).
        import flashinfer
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
            convert_flashinfer_moe_output,
            quantize_nvfp4_per_token_input,
        )
        if getattr(self, "expects_unquantized_inputs", False):
            hidden_states, block_scale, per_token_scale = quantize_nvfp4_per_token_input(hidden_states)
        else:
            block_scale, per_token_scale = a1q_scale, None
        defer = output is not None and hasattr(self, "_uses_post_gemm2_hook") and self._uses_post_gemm2_hook(slot_ids.shape[0])
        g1c, g1a, g2a = lc.scalar_slots
        flashinfer_output = flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe(
            topk_ids=(slot_ids.contiguous(), topk_weights.contiguous()),
            routing_bias=None,
            hidden_states=hidden_states,
            hidden_states_scale=block_scale.view(torch.float8_e4m3fn).reshape(*hidden_states.shape[:-1], -1),
            gemm1_weights=lc.slots["w13"],
            gemm1_weights_scale=lc.res_slots["w13_scale"].view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=lc.slots["w2"],
            gemm2_weights_scale=lc.res_slots["w2_scale"].view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=g1c,
            output1_scale_gate_scalar=g1a,
            output2_scale_scalar=g2a,
            num_experts=lc.S + 16,
            top_k=self.topk,
            n_group=0,
            topk_group=0,
            intermediate_size=self.intermediate_size_per_partition,
            local_expert_offset=0,
            local_num_experts=lc.S,
            routed_scaling_factor=None,
            routing_method_type=1,
            do_finalize=output is not None and not defer,
            activation_type=_act_int(activation),
            per_token_scale=per_token_scale,
            output=None if defer else output,
            tune_max_num_tokens=lc.S,
        )
        if defer:
            self._run_post_gemm2_hook(
                convert_flashinfer_moe_output(
                    flashinfer_output, do_finalize=False, num_tokens=slot_ids.shape[0], top_k=self.topk
                ),
                output,
            )
            return None
        if output is not None:
            return None
        return convert_flashinfer_moe_output(
            flashinfer_output, do_finalize=False, num_tokens=hidden_states.shape[0], top_k=self.topk
        )

    def _act_int(activation):
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import activation_to_flashinfer_int
        return activation_to_flashinfer_int(activation)

    if _LOGIT_RING > 0:
        _start_stats_thread()
    def _patch_runner(module):
        R = module.MoERunner
        orig = R._apply_quant_method
        def _apply_quant_method(self, hidden_states, router_logits, shared_experts_input, input_ids=None,
                                shared_experts_overlapping=False, hidden_states_scale=None):
            rt = self.router
            bias = getattr(rt, "e_score_correction_bias", None)
            _cap["logits"] = router_logits; _cap["bias"] = bias
            _ring_push(getattr(self, "layer_name", ""), router_logits)
            if _ROUTER == "ffi" and not self.routed_experts.quant_method.is_monolithic:
                M = router_logits.shape[0]; K = int(getattr(rt, "top_k", 8)); E = router_logits.shape[1]
                rs = float(getattr(rt, "routed_scaling_factor", 1.0) or 1.0)
                if "ROUTER" not in str(getattr(rt, "routed_scale_mode", "ROUTER")):
                    rs = 1.0
                ws = _ffi_ws(M, K, E, router_logits.device)
                _packed, wts, rr = _ffi_route.mono_route(router_logits.contiguous(), bias.contiguous(), ws,
                                                          routed_scaling_factor=rs, n_group=1, topk_group=1)
                tv = wts.float(); ti = rr.to(torch.int32)
                self._maybe_apply_shared_experts(shared_experts_input, module.SharedExpertsOrder.NO_OVERLAP)
                fused_out = self.routed_experts.forward_modular(x=hidden_states, topk_weights=tv, topk_ids=ti,
                                                                shared_experts=self._shared_experts, shared_experts_input=shared_experts_input)
                if shared_experts_overlapping and self._shared_experts is not None:
                    self._shared_experts.wait()
                return (self._shared_experts.output if self._shared_experts is not None else None), fused_out
            if _ROUTER == "trt" and not self.routed_experts.quant_method.is_monolithic:
                M = router_logits.shape[0]; K = int(getattr(rt, "top_k", 8))
                rs = float(getattr(rt, "routed_scaling_factor", 1.0) or 1.0)
                if "ROUTER" not in str(getattr(rt, "routed_scale_mode", "ROUTER")):
                    rs = 1.0
                tv = torch.empty(M, K, dtype=torch.float32, device=router_logits.device)
                ti = torch.empty(M, K, dtype=torch.int32, device=router_logits.device)
                _TRT_ROUTE.NoAuxTc(router_logits.float().contiguous(), bias.float(), 1, 1, K, rs, tv, ti, False, None)
                self._maybe_apply_shared_experts(shared_experts_input, module.SharedExpertsOrder.NO_OVERLAP)
                fused_out = self.routed_experts.forward_modular(x=hidden_states, topk_weights=tv, topk_ids=ti,
                                                                shared_experts=self._shared_experts, shared_experts_input=shared_experts_input)
                if shared_experts_overlapping and self._shared_experts is not None:
                    self._shared_experts.wait()
                return (self._shared_experts.output if self._shared_experts is not None else None), fused_out
            return orig(self, hidden_states, router_logits, shared_experts_input, input_ids,
                        shared_experts_overlapping=shared_experts_overlapping,
                        hidden_states_scale=hidden_states_scale)
        if _CAP_N > 0 or _ROUTER in ("trt", "ffi") or _LOGIT_RING > 0:
            R._apply_quant_method = _apply_quant_method
            _LOG(f"runner seam patched: capture={_CAP_N} router={_ROUTER}")
    targets = {
        "vllm.model_executor.layers.fused_moe.runner.moe_runner": _patch_runner,
        "vllm.model_executor.layers.fused_moe.oracle.nvfp4": _patch_oracle,
        "vllm.model_executor.offloader.uva": _patch_uva,
        "vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe": _patch_experts,
    }

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in targets: return None
            fn = targets.pop(name)
            if not targets:
                try: sys.meta_path.remove(self)
                except ValueError: pass
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None: return None
            loader = spec.loader; orig_exec = loader.exec_module
            def exec_module(module, _orig=orig_exec, _fn=fn):
                _orig(module); _fn(module)
            loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, _Finder())
    _LOG(f"installed: S={S_SLOTS} per_layer={len(_PER_LAYER)} bypass_above_tokens={BYPASS_ABOVE} scalar_fuse={_SCALAR_FUSE}")
