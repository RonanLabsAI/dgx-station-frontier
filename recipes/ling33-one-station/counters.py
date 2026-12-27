"""Use between runs when no requests are in flight."""
import json
import struct
from pathlib import Path

with Path("/dev/shm/ling33-local").open("rb") as f:
    seq, completed, timeouts, rows, tokens, wait_ns, waits = struct.unpack("<7q", f.read(56))
print(json.dumps({"published": seq, "completed": completed, "timeouts": timeouts, "rows": rows, "tokens": tokens,
                  "wait_ns": wait_ns, "waits": waits, "mean_wait_us": wait_ns / max(1, waits) / 1000}, indent=2))
if timeouts or seq != completed or not rows:
    raise RuntimeError("invalid RTX worker counters")
