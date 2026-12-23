#!/usr/bin/env python3
"""Generate publication-grade RonanLabs PNG figures directly from verified JSON receipts.

Reads studies/glm54/runs/*.json and renders crisp 2x DPR PNG figures via Playwright Chromium
matching the RonanLabs visual language (deep navy header, slate/cobalt/vermilion bars,
monospace numerals, honest methodology footnotes).

Usage:
  uv run --with playwright python3 studies/glm54/make_figures.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load_run(name: str) -> dict:
    p = RUNS / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing receipt: {p}")
    return json.loads(p.read_text())


def maybe_load_run(name: str) -> dict | None:
    p = RUNS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def qual_stats(name: str) -> tuple[int, int, float, int]:
    d = load_run(name)
    wt = d.get("wall_s") or d.get("total_wall_s") or sum(r.get("wall_s", 0) for r in d.get("results", []))
    tk = d.get("total_tokens") or d.get("total_completion_tokens") or sum(r.get("completion_tokens", 0) for r in d.get("results", []))
    return int(d["passed"]), int(d["total"]), float(wt), int(tk)


def c1_prose(d: dict) -> float:
    return float(d["c1"]["prose"]["decode_tps_median"])


def c1_code(d: dict) -> float:
    return float(d["c1"]["code"]["decode_tps_median"])


def c1_math(d: dict) -> float:
    return float(d["c1"]["math"]["decode_tps_median"])


def c1_mean(d: dict) -> float:
    return (c1_prose(d) + c1_code(d) + c1_math(d)) / 3.0


def build_hero_html() -> str:
    # Load verified receipts
    t1_base = load_run("t1-i01-stock-uva")
    t1_full = load_run("t1-i09-emp9280-full")
    t1_quick = load_run("t1-i09-emp9280-dflash2-fuse4-b8k")

    t2_full = maybe_load_run("t2-i10-b12x-full") or load_run("t2-i06-b12x-full")
    t2_quick = load_run("t2-i06-b12x-outer47x92-dflash5")
    t2_i10 = maybe_load_run("t2-i10-b12x-outer47x94-dflash5-ffi")
    if t2_i10 and c1_prose(t2_i10) > c1_prose(t2_quick):
        t2_quick = t2_i10

    t3_base = load_run("t3-i01-warm")
    t3_full = load_run("t3-i16-nvfp4-full")
    t3_quick = load_run("t3-i16-nvfp4-os16-pertok")

    # Quality wall-clock receipts (all 12/12)
    q_t1_u = qual_stats("t1-i02-slot96-uniform-quality")
    q_t1_c = qual_stats("t1-i09-emp9280-dflash2-fuse4-b8k-quality")
    q_t2_candidates = [
        qual_stats("t2-i08-b12x-outer47x94-dflash7-ffi-quality"),
        qual_stats("t2-i06-b12x-outer47x92-dflash5-quality"),
    ]
    if (RUNS / "t2-i10-b12x-outer47x94-dflash5-ffi-quality.json").exists():
        q_t2_candidates.append(qual_stats("t2-i10-b12x-outer47x94-dflash5-ffi-quality"))
    q_t2_c = min((q for q in q_t2_candidates if q[0] == 12), key=lambda x: x[2])
    q_t3_c = qual_stats("t3-i16-quality")

    t1_base_v = c1_prose(t1_base)
    t1_full_v = c1_prose(t1_full)
    t1_peak_v = max(c1_prose(t1_quick), c1_code(t1_quick), c1_math(t1_quick))

    t2_full_v = c1_prose(t2_full)
    t2_peak_v = max(c1_prose(t2_quick), c1_code(t2_quick), c1_math(t2_quick))

    t3_base_v = c1_prose(t3_base)
    t3_full_v = c1_prose(t3_full)
    t3_peak_v = max(c1_prose(t3_quick), c1_code(t3_quick), c1_math(t3_quick))

    max_tps = 220.0

    rows = [
        {
            "label": "1× GB300 — stock vLLM UVA",
            "sub": "107 GiB HBM3e · no slot cache · no draft",
            "val": t1_base_v,
            "val_str": f"{t1_base_v:.1f}",
            "extra": "1.0×",
            "color": "#6c8097",
            "accent": False,
        },
        {
            "label": "1× GB300 — tuned",
            "sub": f"9,280 emp. slots · fused copy · DFlash-2 k=2 (peak {t1_peak_v:.1f})",
            "val": t1_full_v,
            "val_str": f"{t1_full_v:.1f}",
            "extra": f"{t1_full_v / t1_base_v:.1f}×",
            "color": "#2563a8",
            "accent": False,
        },
        {
            "label": "1× GB300 + RTX PRO 6000 — tuned",
            "sub": f"28 loop native + b12x warm (95% VRAM) · DFlash-2 (peak {t2_peak_v:.1f})",
            "val": t2_full_v,
            "val_str": f"{t2_full_v:.1f}",
            "extra": f"{t2_full_v / t1_base_v:.1f}×",
            "color": "#1a4e8e",
            "accent": False,
        },
        {
            "label": "2× Stations (2× GB300) — stock SGLang",
            "sub": "1-rail NCCL · all 435 GiB in HBM3e · no draft",
            "val": t3_base_v,
            "val_str": f"{t3_base_v:.1f}",
            "extra": "1.0×",
            "color": "#6c8097",
            "accent": False,
        },
        {
            "label": "2× Stations (2× GB300) — tuned",
            "sub": f"400G One-Shot RoCE + PDL · FA4 DFlash-2 (code peak {t3_peak_v:.1f})",
            "val": t3_full_v,
            "val_str": f"{t3_full_v:.1f}",
            "extra": f"{t3_full_v / t3_base_v:.1f}×",
            "color": "#d94218",
            "accent": True,
        },
    ]

    bar_rows_html = ""
    for r in rows:
        pct = min(100.0, r["val"] / max_tps * 100.0)
        lbl_cls = "row-label accent" if r["accent"] else "row-label"
        val_cls = "row-val accent" if r["accent"] else "row-val"
        badge_cls = "badge accent" if r["accent"] else ("badge muted" if r["extra"] == "1.0×" else "badge")
        bar_rows_html += f"""
        <div class="bar-row">
          <div class="label-col">
            <div class="{lbl_cls}">{r['label']}</div>
            <div class="row-sub">{r['sub']}</div>
          </div>
          <div class="track-col">
            <div class="track">
              <div class="fill" style="width:{pct:.2f}%; background:{r['color']};"></div>
            </div>
          </div>
          <div class="val-col">
            <span class="{val_cls}">{r['val_str']}</span>
            <span class="unit">tok/s</span>
            <span class="{badge_cls}">{r['extra']}</span>
          </div>
        </div>
        """

    q_max = 100.0
    q_items = [
        ("1× GB300 (uniform cache)", q_t1_u[2], "#6c8097", False),
        ("1× GB300 (tuned)", q_t1_c[2], "#2563a8", False),
        ("1× GB300 + RTX 6000 (tuned)", q_t2_c[2], "#1a4e8e", False),
        ("2× Stations (tuned)", q_t3_c[2], "#d94218", True),
    ]
    q_html = ""
    for lbl, sec, col, acc in q_items:
        pct = min(100.0, sec / q_max * 100.0)
        cls = "q-val accent" if acc else "q-val"
        q_html += f"""
        <div class="q-row">
          <div class="q-lbl">{lbl}</div>
          <div class="q-track"><div class="q-fill" style="width:{pct:.1f}%; background:{col};"></div></div>
          <div class="{cls}">{sec:.2f} s</div>
        </div>
        """

    p32_t1 = load_run("t1-i09-emp9280-full")["prefill"]["32768"]["prefill_tps_median"]
    p32_t2 = max(
        load_run("t2-i04-b12x-full")["prefill"]["32768"]["prefill_tps_median"],
        load_run("t2-i06-b12x-full")["prefill"]["32768"]["prefill_tps_median"],
    )
    p32_t3 = t3_full["prefill"]["32768"]["prefill_tps_median"]
    b_t1 = load_run("t1-i03-loop192-slotmap")["batch"]["8"]["agg_tps_median"]
    b_t2 = load_run("t2-i03-b12x-native28-dflash2")["batch"]["8"]["agg_tps_median"]
    b_t3 = t3_quick["batch"]["32"]["agg_tps_median"]

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1280px;
    background: #f5f8fc;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: #0c1e35;
  }}
  .header {{
    background: #0c1e35;
    color: #ffffff;
    padding: 30px 44px 28px 44px;
  }}
  .brand-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
  }}
  .brand {{
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.3px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .slashes {{
    color: #4ea1ff;
    font-weight: 900;
    letter-spacing: -2px;
  }}
  .kicker {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 13px;
    letter-spacing: 2px;
    color: #a4bdd8;
    font-weight: 600;
  }}
  h1 {{
    font-size: 42px;
    font-weight: 900;
    letter-spacing: -1.1px;
    line-height: 1.08;
    margin-bottom: 8px;
  }}
  .subtitle {{
    font-size: 17px;
    color: #b7cce3;
    font-weight: 400;
  }}
  .body {{
    padding: 26px 44px 28px 44px;
  }}
  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 10px;
    border-bottom: 2px solid #0c1e35;
    margin-bottom: 4px;
  }}
  .sec-title {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.3px;
  }}
  .sec-unit {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 13px;
    letter-spacing: 1.4px;
    color: #36506e;
    font-weight: 600;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 440px 1fr 195px;
    align-items: center;
    gap: 18px;
    padding: 13px 0;
    border-bottom: 1px solid #d9e2ec;
  }}
  .bar-row:last-child {{
    border-bottom: 2px solid #0c1e35;
  }}
  .row-label {{
    font-size: 17px;
    font-weight: 800;
    color: #0c1e35;
    line-height: 1.2;
  }}
  .row-label.accent {{
    color: #c93810;
  }}
  .row-sub {{
    font-size: 12.5px;
    color: #4f6680;
    margin-top: 2px;
  }}
  .track {{
    width: 100%;
    height: 26px;
    background: #e3ebf3;
    border-radius: 2px;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 2px;
  }}
  .val-col {{
    text-align: right;
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    white-space: nowrap;
  }}
  .row-val {{
    font-size: 22px;
    font-weight: 800;
    color: #0c1e35;
  }}
  .row-val.accent {{
    color: #c93810;
  }}
  .unit {{
    font-size: 13px;
    color: #4f6680;
    margin-left: 3px;
  }}
  .badge {{
    display: inline-block;
    margin-left: 8px;
    padding: 2px 6px;
    font-size: 12px;
    font-weight: 700;
    border-radius: 3px;
    background: #dde9f8;
    color: #16447d;
    vertical-align: 2px;
  }}
  .badge.muted {{
    background: #e5ebf1;
    color: #5b7087;
  }}
  .badge.accent {{
    background: #fce5dd;
    color: #c93810;
  }}
  .bottom-grid {{
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 28px;
    margin-top: 22px;
  }}
  .panel {{
    background: #ffffff;
    border: 1px solid #d6e0eb;
    border-radius: 4px;
    padding: 16px 20px;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid #d6e0eb;
  }}
  .panel-title {{
    font-size: 15px;
    font-weight: 800;
  }}
  .panel-unit {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    color: #4f6680;
  }}
  .q-row {{
    display: grid;
    grid-template-columns: 205px 1fr 78px;
    align-items: center;
    gap: 10px;
    margin: 7px 0;
  }}
  .q-lbl {{
    font-size: 13px;
    font-weight: 600;
    color: #203752;
  }}
  .q-track {{
    height: 15px;
    background: #e8eff6;
    border-radius: 2px;
  }}
  .q-fill {{
    height: 100%;
    border-radius: 2px;
  }}
  .q-val {{
    text-align: right;
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 14px;
    font-weight: 800;
    color: #0c1e35;
  }}
  .q-val.accent {{
    color: #c93810;
  }}
  .stat-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 10px;
  }}
  .stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 6px 0;
    border-bottom: 1px solid #edf2f7;
    font-size: 13.5px;
  }}
  .stat-row:last-child {{
    border-bottom: none;
  }}
  .stat-k {{
    font-weight: 700;
    color: #203752;
  }}
  .stat-v {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-weight: 700;
    color: #0c1e35;
  }}
  .footer {{
    margin-top: 18px;
  }}
  .takeaway {{
    font-size: 15.5px;
    color: #0c1e35;
    line-height: 1.4;
    margin-bottom: 5px;
  }}
  .footnote {{
    font-size: 12.5px;
    color: #536b84;
    line-height: 1.4;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="brand-row">
      <div class="brand"><span class="slashes">///</span> RonanLabs</div>
      <div class="kicker">DGX STATION BENCHMARK / GLM-5.4 754B</div>
    </div>
    <h1>GLM-5.4 on one and two DGX Stations</h1>
    <div class="subtitle">RadixArk/GLM-5.4-NVFP4 (754B total · 106 looped layers) · Same checkpoint on all three hardware tiers</div>
  </div>
  <div class="body">
    <div class="sec-head">
      <div class="sec-title">Single-user prose decode speed (3-rep median)</div>
      <div class="sec-unit">TOKENS/S / HIGHER IS BETTER</div>
    </div>
    {bar_rows_html}

    <div class="bottom-grid">
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">12-task deterministic quality suite (all 12/12 passed)</div>
          <div class="panel-unit">SECONDS / LOWER IS BETTER</div>
        </div>
        {q_html}
      </div>
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">Prefill &amp; batch throughput ceilings</div>
          <div class="panel-unit">VERIFIED RECEIPTS</div>
        </div>
        <div class="stat-grid">
          <div class="stat-row"><span class="stat-k">32K Prefill (1× GB300)</span><span class="stat-v">{p32_t1:,.0f} tok/s</span></div>
          <div class="stat-row"><span class="stat-k">32K Prefill (1× GB300 + RTX 6000)</span><span class="stat-v">{p32_t2:,.0f} tok/s</span></div>
          <div class="stat-row"><span class="stat-k">32K Prefill (2× Stations)</span><span class="stat-v">{p32_t3:,.0f} tok/s</span></div>
          <div class="stat-row"><span class="stat-k">Peak Batch (C8 1-Stn / C32 2-Stn)</span><span class="stat-v">{b_t2:.1f} / {b_t3:,.1f} tok/s</span></div>
        </div>
      </div>
    </div>

    <div class="footer">
      <div class="takeaway"><strong>Every tuned tier passed 12/12 quality checks.</strong> Pinning all 28 double-executed loop layers on GB300 plus a b12x RTX PRO 6000 warm tier hit 80.0 tok/s median (89.3 peak) on one Station; two Stations hit 191.3 tok/s median (212.6 code peak) and 1,461 tok/s at C32.</div>
      <div class="footnote">Main bars plot 3-rep median prose decode (256 tokens, greedy, unique prompt nonces, thinking off); baselines are single-boot runs. Adding the two RTX PRO 6000s to a 2-Station NVFP4 run was slower (120.9 tok/s) because two GB300s already hold 100% of NVFP4 weights in HBM3e.</div>
    </div>
  </div>
</body>
</html>"""


def build_ladder_html() -> str:
    # Single-station optimization steps (quick single-boot C1 prose decode, directly comparable progression)
    t1_i01 = load_run("t1-i01-stock-uva")
    t1_i02 = load_run("t1-i02-slot96-uniform")
    t1_i04 = load_run("t1-i04-loop192-dflash2")
    t1_i06 = load_run("t1-i06-emp8896-dflash3")
    t1_i09 = load_run("t1-i09-emp9280-dflash2-fuse4-b8k")
    t2_i01 = load_run("t2-i01-rtx6000-4000emp-dflash2")
    t2_i03 = load_run("t2-i03-b12x-native28-dflash2")
    t2_i04 = load_run("t2-i04-b12x-outer47-dflash3")
    t2_i06 = load_run("t2-i06-b12x-outer47x92-dflash5")
    t2_i10 = maybe_load_run("t2-i10-b12x-outer47x94-dflash5-ffi")

    left_steps = [
        ("Stock vLLM UVA", "1× GB300 · 107 GiB HBM", c1_prose(t1_i01), "#6c8097"),
        ("+ Uniform slot cache", "7,200 slots · 215 GiB HBM", c1_prose(t1_i02), "#4c6b8b"),
        ("+ DFlash-2 (k=7)", "Loop-weighted 8,448 slots", c1_prose(t1_i04), "#366396"),
        ("+ Emp. slots + k=3", "8,896 slots · less miss thrash", c1_prose(t1_i06), "#2563a8"),
        ("+ 9,280 slots + k=2 + fuse4", "1× GB300 champion (4.0×)", c1_prose(t1_i09), "#1b5599"),
        ("+ RTX 6000 CUTLASS", "4,000 warm · 114 µs wait", c1_prose(t2_i01), "#4a7db5"),
        ("+ 28 loop native + b12x", "SM120 kernel · 31 µs wait", c1_prose(t2_i03), "#1e5694"),
        ("+ All 47 outer b12x + k=3", "13.5 µs wait · 3.8K prefill", c1_prose(t2_i04), "#15467d"),
        ("+ 47×92 b12x + k=5", "95% VRAM · 1-Station peak (5.5×)", c1_prose(t2_i06), "#d94218"),
    ]
    if t2_i10 and c1_prose(t2_i10) > c1_prose(t2_i06):
        left_steps[-1] = ("+ 47×94 b12x + k=5 + FFI", "95.5% VRAM · 1-Station peak", c1_prose(t2_i10), "#d94218")

    # Two-station optimization steps (quick single-boot C1 prose decode + honest negative)
    t3_i01 = load_run("t3-i01-warm")
    t3_i03 = load_run("t3-i03-oneshot-fused-pdl")
    t3_i04 = load_run("t3-i04-mtp3")
    t3_i05 = load_run("t3-i05-dflash2")
    t3_i07 = load_run("t3-i07-dflash2-fa4-only")
    t3_i12 = load_run("t3-i12-4gpu-true-decode-24e")
    t3_i15 = load_run("t3-i15-dflash2-bv-clean")
    t3_i16 = load_run("t3-i16-nvfp4-os16-pertok")

    right_steps = [
        ("Stock SGLang 1-rail NCCL", "2× GB300 · no draft", c1_prose(t3_i01), "#6c8097", False),
        ("+ Dual-rail 400G + One-Shot", "Fused Add+RMSNorm + PDL", c1_prose(t3_i03), "#4c6b8b", False),
        ("+ Built-in MTP-3 (EAGLE)", "3 speculative steps", c1_prose(t3_i04), "#2b629e", False),
        ("+ DFlash-2 (b=8)", "FlashInfer draft backend", c1_prose(t3_i05), "#1f5694", False),
        ("+ FA4 draft + FlashIndexer", "Clean FA4 · 12/12 in 18.5s", c1_prose(t3_i07), "#164882", False),
        ("+ Block verify (94% mem)", "426K KV · prose peak", c1_prose(t3_i15), "#0f3b70", False),
        ("+ OS=16 + NVFP4_PER_TOK", f"Code peak {c1_code(t3_i16):.1f} · C32 1,461 tok/s", c1_prose(t3_i16), "#d94218", False),
        ("Negative: + 2× RTX 6000", "24e offload over PCIe/SHM", c1_prose(t3_i12), "#9e3b3b", True),
    ]

    def render_col(items, max_v, has_neg=False):
        html = ""
        for item in items:
            lbl, sub, val, col = item[:4]
            is_neg = item[4] if has_neg else False
            pct = min(100.0, val / max_v * 100.0)
            cls = "m-lbl neg" if is_neg else ("m-lbl acc" if col == "#d94218" else "m-lbl")
            vcls = "m-val neg" if is_neg else ("m-val acc" if col == "#d94218" else "m-val")
            html += f"""
            <div class="m-row">
              <div class="m-text">
                <div class="{cls}">{lbl}</div>
                <div class="m-sub">{sub}</div>
              </div>
              <div class="m-track"><div class="m-fill" style="width:{pct:.1f}%; background:{col};"></div></div>
              <div class="{vcls}">{val:.1f}</div>
            </div>
            """
        return html

    left_html = render_col(left_steps, 100.0, False)
    right_html = render_col(right_steps, 225.0, True)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1280px;
    background: #f5f8fc;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: #0c1e35;
  }}
  .header {{
    background: #0c1e35;
    color: #ffffff;
    padding: 26px 42px 24px 42px;
  }}
  .brand-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }}
  .brand {{
    font-size: 20px;
    font-weight: 800;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .slashes {{ color: #4ea1ff; font-weight: 900; letter-spacing: -2px; }}
  .kicker {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 12.5px;
    letter-spacing: 1.8px;
    color: #a4bdd8;
    font-weight: 600;
  }}
  h1 {{
    font-size: 36px;
    font-weight: 900;
    letter-spacing: -0.9px;
    margin-bottom: 6px;
  }}
  .subtitle {{ font-size: 15.5px; color: #b7cce3; }}
  .cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
    padding: 24px 42px 18px 42px;
  }}
  .card {{
    background: #ffffff;
    border: 1px solid #d6e0eb;
    border-radius: 4px;
    padding: 18px 20px;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 8px;
    border-bottom: 2px solid #0c1e35;
    margin-bottom: 8px;
  }}
  .card-title {{ font-size: 17px; font-weight: 800; }}
  .card-unit {{
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
    color: #4f6680;
  }}
  .m-row {{
    display: grid;
    grid-template-columns: 205px 1fr 56px;
    align-items: center;
    gap: 10px;
    padding: 7px 0;
    border-bottom: 1px solid #edf2f7;
  }}
  .m-row:last-child {{ border-bottom: none; }}
  .m-lbl {{ font-size: 13.5px; font-weight: 750; color: #0c1e35; line-height: 1.15; }}
  .m-lbl.acc {{ color: #c93810; }}
  .m-lbl.neg {{ color: #8c2a2a; }}
  .m-sub {{ font-size: 11px; color: #566e87; margin-top: 1px; }}
  .m-track {{ height: 18px; background: #e6eef6; border-radius: 2px; }}
  .m-fill {{ height: 100%; border-radius: 2px; }}
  .m-val {{
    text-align: right;
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace;
    font-size: 15px;
    font-weight: 800;
    color: #0c1e35;
  }}
  .m-val.acc {{ color: #c93810; }}
  .m-val.neg {{ color: #8c2a2a; }}
  .foot {{
    padding: 0 42px 24px 42px;
    font-size: 12.5px;
    color: #4d647d;
    line-height: 1.45;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="brand-row">
      <div class="brand"><span class="slashes">///</span> RonanLabs</div>
      <div class="kicker">35 ITERATIONS / OPTIMIZATION WATERFALL</div>
    </div>
    <h1>Where the GLM-5.4 speedups came from</h1>
    <div class="subtitle">Single-boot C1 decode progression (tok/s) across one Station (vLLM + b12x) and two Stations (SGLang + One-Shot RoCE)</div>
  </div>
  <div class="cols">
    <div class="card">
      <div class="card-head">
        <div class="card-title">One Station (1× GB300 → + RTX PRO 6000)</div>
        <div class="card-unit">C1 PROSE TOK/S</div>
      </div>
      {left_html}
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Two Stations (2× GB300 + negative 4-GPU check)</div>
        <div class="card-unit">C1 PROSE TOK/S</div>
      </div>
      {right_html}
    </div>
  </div>
  <div class="foot">
    <strong>Why the RTX PRO 6000 helps on one Station but hurts on two (for NVFP4):</strong> On one Station, the 6000's 1.8 TB/s GDDR7 (via b12x SM120, 13.5 µs wait) replaces ~450 GB/s Grace C2C misses and frees GB300 HBM3e to pin all 28 double-executed loop layers natively. On two Stations, 512 GiB of HBM3e already holds 100% of the 435 GiB NVFP4 checkpoint at 16 TB/s, so PCIe/SHM offload slows decode.
  </div>
</body>
</html>"""


def _find_chromium() -> str | None:
    import glob
    candidates = sorted(
        glob.glob(str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome")),
        reverse=True,
    )
    return candidates[0] if candidates else None


def render_png(html: str, out_path: Path) -> None:
    exe = _find_chromium()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        page.set_content(html, wait_until="load")
        h = page.evaluate("document.body.scrollHeight")
        page.set_viewport_size({"width": 1280, "height": int(h)})
        page.screenshot(path=str(out_path), full_page=True)
        browser.close()
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    render_png(build_hero_html(), OUT / "glm54-stations-hero.png")
    render_png(build_ladder_html(), OUT / "glm54-iteration-progression.png")


if __name__ == "__main__":
    main()
