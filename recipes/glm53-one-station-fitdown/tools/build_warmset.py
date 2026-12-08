"""Route B: choose the RTX PRO 6000's warm experts from a slot-cache miss histogram.

Greedy over (layer, expert) pairs by miss count, until the capacity in experts is used; each layer's count is then
rounded down to a multiple of --round (one b12x weight plan per distinct count) with at least --min per hooked layer
when that layer has any misses. Reports the share of measured misses the set would have removed (an upper bound on
the first-order effect: removing warm routes from the ring also frees slots for the rest).

  python3 build_warmset.py miss-hist-0.json --capacity 3600 --out rowmap.json
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("hist")
    p.add_argument("--capacity", type=int, required=True, help="total warm experts on the 6000")
    p.add_argument("--round", type=int, default=8)
    p.add_argument("--max-per-layer", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    h = json.load(open(a.hist))
    pairs = []
    total = 0
    for layer, d in h.items():
        for e, c in enumerate(d["hist"]):
            total += c
            if c > 0:
                pairs.append((c, int(layer), e))
    pairs.sort(reverse=True)
    chosen = {}
    for c, layer, e in pairs:
        if sum(len(v) for v in chosen.values()) >= a.capacity:
            break
        lst = chosen.setdefault(layer, [])
        if len(lst) < a.max_per_layer:
            lst.append((c, e))
    layers, covered = {}, 0
    for layer, lst in sorted(chosen.items()):
        n = len(lst) // a.round * a.round
        if n == 0:
            continue
        keep = sorted(lst, reverse=True)[:n]
        covered += sum(c for c, _ in keep)
        layers[str(layer)] = {"warm": sorted(e for _, e in keep), "misses_covered": sum(c for c, _ in keep),
                              "misses_layer": sum(h[str(layer)]["hist"])}
    n_warm = sum(len(v["warm"]) for v in layers.values())
    steps = max(d["steps"] for d in h.values())
    summary = {"source": a.hist, "capacity": a.capacity, "warm_experts": n_warm, "layers": len(layers),
               "distinct_counts": sorted({len(v["warm"]) for v in layers.values()}),
               "misses_total": total, "misses_covered": covered, "share_covered": round(covered / max(total, 1), 4),
               "misses_per_layer_step": round(total / max(steps, 1) / len(h), 3), "steps_per_layer": steps}
    json.dump({"summary": summary, "layers": layers}, open(a.out, "w"), indent=0)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
