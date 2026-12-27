"""Decode-only Ling cache. Keep the stock kernel for prefill and for the drafter."""
import ctypes as ct
import json
import os
import re
import threading
import time
from pathlib import Path

import torch

ptr = ct.c_void_p
lib = ct.CDLL("/kit/cache.so")
lib.update.argtypes = [ptr, ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ptr, ct.c_int]
lib.update.restype = ct.c_int
maximum = int(os.getenv("CACHE_MAX", "24"))
capacity = int(os.getenv("SLOTS", "288"))
blocks = int(os.getenv("COPY_BLOCKS", "2160"))
peer_enabled = os.getenv("PEER") == "1"
extra = int(os.getenv("EXTRA", "0"))
split = os.getenv("SPLIT", "0") == "1"
small_prefill = int(os.environ.get("SMALL_PREFILL", "0"))
registry: dict[int, "Cache"] = {}


@torch.inference_mode()
def snapshot():
    path = Path("/out/dump")
    while True:
        time.sleep(1)
        control = Path("/out/width")
        if peer_enabled and control.exists():
            width = int(control.read_text())
            assert 0 <= width <= 160
            for c in registry.values():
                c.peer.limit.fill_(width)
            torch.cuda.synchronize()
            control.unlink()
        if path.exists():
            data = {}
            for lid, c in list(registry.items()):
                state = c.state.cpu().tolist()
                data[lid] = {"steps": state[0], "miss": state[1538:2050], "routes": state[2050:2562]}
            path.with_name("stats.json").write_text(json.dumps(data))
            path.unlink()


class Cache:
    def __init__(self, lid, inputs, n):
        self.lid = lid
        self.n = n
        assert 0 < maximum * 8 <= n <= 496
        self.inputs = inputs
        assert [x.nbytes // 512 for x in inputs] == [5242880, 2621440, 655360, 327680, 4, 4, 4], [
            (x.shape, x.dtype) for x in inputs]
        assert all(x.is_contiguous() and x.is_cuda and x.shape[0] == 512 for x in inputs)
        assert all(x.dtype == torch.float32 for x in inputs[4:])
        self.device = inputs[0].device
        self.state = torch.zeros(2 + 7 * 512, device=self.device, dtype=torch.int32)
        self.rows = [torch.empty((n, *x.shape[1:]), device=self.device, dtype=x.dtype) for x in inputs]
        self.w1, self.w2, self.s1, self.s2, self.g1, self.ga, self.g2 = self.rows
        self.src = (ptr * 7)(*[x.data_ptr() for x in inputs])
        self.dst = (ptr * 7)(*[x.data_ptr() for x in self.rows])
        self.checked = False
        if peer_enabled:
            import ling_peer
            self.peer = ling_peer.Client(lid, self.device)

    def lookup(self, ids):
        assert ids.dtype == torch.int32 and ids.is_contiguous() and ids.numel() <= self.n
        out = torch.empty_like(ids)
        rc = lib.update(torch.cuda.current_stream().cuda_stream, self.state.data_ptr(), ids.data_ptr(),
                        out.data_ptr(), ids.numel(), self.n, self.src, self.dst, blocks)
        if rc:
            raise RuntimeError(f"CUDA cache launch failed with {rc}")
        return out


def forward(obj, output, x, w1, w2, weights, ids, act, total, scale, original):
    lid = int(re.findall(r"layers\.(\d+)", obj.ling_name)[-1])
    if lid not in registry:
        qc = obj.quant_config
        inputs = [w1, w2, qc.w1_scale, qc.w2_scale, obj.g1_scale_c, qc.g1_alphas, qc.g2_alphas]
        registry[lid] = Cache(lid, inputs, capacity + (extra if lid < 14 else 0))
        if len(registry) == 60:
            print(f"Ling cache built for 60 layers, {capacity} base slots plus {extra} for layers 4..13, peer={peer_enabled}", flush=True)
            threading.Thread(target=snapshot, daemon=True).start()
    if not peer_enabled and 2 * maximum < x.shape[0] <= small_prefill and scale is None and output is not None:
        for start in range(0, x.shape[0], maximum):
            part = slice(start, start + maximum)
            forward(obj, output[part], x[part], w1, w2, weights[part], ids[part], act, total, None, original)
        return None
    if split and maximum < x.shape[0] <= 2 * maximum and scale is None and output is not None:
        mid = (x.shape[0]+1)//2
        for part in (slice(0, mid), slice(mid, None)):
            forward(obj, output[part], x[part], w1, w2, weights[part], ids[part], act, total, None, original)
        return None
    if x.shape[0] > maximum or not x.shape[0]:
        return original(output, x, w1, w2, weights, ids, act, total, scale)
    c = registry[lid]
    real_ids = ids
    if peer_enabled:
        ids, ticket = c.peer.start(x, ids, weights)
    mapped = c.lookup(ids.contiguous())
    result = original(output, x, c.w1, c.w2, weights, mapped, act, 512, scale, c)
    if peer_enabled:
        assert output is not None and result is None
        c.peer.finish(output, ticket)
    if not c.checked and output is not None and not torch.cuda.is_current_stream_capturing():
        ref = torch.empty_like(output)
        original(ref, x, w1, w2, weights, real_ids, act, total, scale)
        if torch.isfinite(ref).all() and ref.abs().max() > 0:
            cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), output.float().flatten(), dim=0).item()
            print(f"Ling check layer={lid} cos={cos:.7f}", flush=True)
            if not cos > (0.94 if peer_enabled else 0.999):
                raise RuntimeError(f"Expert mismatch layer={lid} cosine={cos}")
            c.checked = True
    return result
