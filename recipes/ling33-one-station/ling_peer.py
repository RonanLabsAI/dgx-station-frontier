"""Send warm routes to a single RTX worker before the GB300 cache lookup."""
import ctypes as ct
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

import peer_tier_v4 as pt

peer = None
fast = os.environ.get("FUSED_PACK", "1") == "1"
if fast:
    ptr = ct.c_void_p
    lib = ct.CDLL("/kit/pack.so")
    lib.route.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ct.c_int, ptr]
    lib.route.restype = ct.c_int

raw = json.loads(Path("/kit/warm.json").read_text())
warm = pt.rank_warm(raw, 0, 512)


@triton.jit
def _lookup(ids, lut, wid, gbid, limit, N: tl.constexpr, PAD: tl.constexpr):
    i = tl.arange(0, PAD)
    expert = tl.load(ids+i, mask=i<N, other=512)
    code = tl.load(lut + expert, mask=(expert >= 0) & (expert < 512), other=-1)
    active = (code >= 0) & ((code >> 10) < tl.load(limit))
    tl.store(wid+i, tl.where(active, code & 1023, -1), mask=i<N)
    tl.store(gbid+i, tl.where(active, 512, expert), mask=i<N)


class Client:
    def __init__(self, lid, device):
        global peer
        if peer is None:
            peer = pt.PeerTierV4(device)
            ready, digest, rank = peer.serving()
            if not ready or digest != pt.warm_hash(warm) or rank != 0:
                raise RuntimeError("Ling sidecar is missing or has the wrong expert map")
        self.link = peer
        self.lid = lid
        order = raw["layers"][str(lid)]["warm"]
        assert len(set(order)) == len(order) == peer.warm_count(lid)
        lut = torch.full((512,), -1, dtype=torch.int32, device="cpu")
        for priority, expert in enumerate(order):
            lut[expert] = (priority << 10) + warm[lid].index(expert)
        self.lut = lut.to(device)
        self.limit = torch.full((1,), len(order), dtype=torch.int32, device=device)

        if fast:
            self.gbid = torch.empty((32, 8), dtype=torch.int32, device=device)
            self.pos = torch.empty(32, dtype=torch.int32, device=device)
            self.count = torch.empty(1, dtype=torch.int32, device=device)
            self.live = torch.empty(32, dtype=torch.int8, device=device)
            self.io = (ptr * 9)(*[a.data_ptr() for a in (
                self.lut, self.limit, peer.pids, self.gbid, self.pos, self.count, self.live, peer.pw, peer.px)])

    def start(self, x, ids, weights):
        assert x.dtype == torch.bfloat16 and x.shape[1] == 4096
        ids = ids.contiguous()
        if fast:
            m = x.shape[0]
            assert m <= 32 and x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
            assert ids.dtype == torch.int32 and ids.shape == (m, 8)
            weights = weights.float().contiguous()
            rc = lib.route(torch.cuda.current_stream().cuda_stream, x.data_ptr(), x.stride(0),
                           ids.data_ptr(), weights.data_ptr(), m, self.io)
            if rc:
                raise RuntimeError(f"CUDA remote packing failed with {rc}")
            pt._publish[(1,)](self.link.words, self.link.header, self.link.seq, self.lid,
                              self.count, m, self.link.pids, K=8, PAD=32, KP=8, LANES=256)
            return self.gbid[:m], (self.live[:m], self.pos[:m], self.count)
        wid, gbid = torch.empty_like(ids), torch.empty_like(ids)
        n = ids.numel()
        _lookup[(1,)](ids, self.lut, wid, gbid, self.limit, N=n, PAD=triton.next_power_of_2(n))
        return gbid, self.link.send(x, wid, weights, self.lid)

    def finish(self, output, ticket):
        self.link.finish(output, *ticket)
