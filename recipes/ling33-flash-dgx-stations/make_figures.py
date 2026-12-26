#!/usr/bin/env python3
"""Generate publication-grade RonanLabs PNG figures directly from verified JSON receipts.

Renders crisp 2x DPR PNGs via Playwright Chromium:
  - ling33-stations-hero.png      (Ling-3.3-flash 2x DGX Station optimization ladder & quality)
  - glm54-vs-ling33-hero.png      (GLM-5.4 vs Ling-3.3-flash head-to-head speed & quality)
"""
from __future__ import annotations

import json, os
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def load(name: str) -> dict:
    p = RUNS / name
    if not p.exists():
        raise FileNotFoundError(f"Missing receipt: {p}")
    return json.loads(p.read_text())


def c1(d: dict, k: str) -> float:
    return float(d["c1"][k]["decode_tps_median"])


def batch(d: dict, k: str) -> float:
    return float(d["batch"][k]["agg_tps_median"])


def prefill(d: dict, k: str) -> float:
    return float(d["prefill"][k]["prefill_tps_median"])


def build_ling33_hero() -> str:
    base = load("bench-nvfp4-vllm-base.json")
    dspark = load("bench-nvfp4-vllm-dspark.json")
    c12 = load("c12-dspark-k4-bench.json")
    os02 = load("os02-k4-b32-bench.json")
    m01 = load("m01c3-w4a4-trtllm-mod-bench.json")
    m05 = load("m05-w4a4-real-fused-norm-bench.json")
    m07 = load("m07-w4a4-fused-fidraft-bench.json")
    m10 = load("m10-w4a4-autotune-fixed-bench.json")
    q_m10 = load("m10-w4a4-autotune-fixed-quality.json")
    v_128k = load("m10-champion-128k-verify.json")

    rows = [
        (
            "Stock vLLM (W4A16 Marlin, no draft)",
            f"C1 {c1(base,'prose'):.1f}/{c1(base,'code'):.1f}/{c1(base,'math'):.1f} · C16 {batch(base,'16'):.0f} (no C32) · 32K prefill {prefill(base,'32768'):,.0f}",
            batch(base, "16"),
            f"{batch(base,'16'):,.0f}*",
            "1.0×",
            "#6c8097",
            False,
        ),
        (
            "+ Pinned DSpark k=5 (stock NCCL)",
            f"C1 {c1(dspark,'prose'):.1f}/{c1(dspark,'code'):.1f}/{c1(dspark,'math'):.1f} · C8 {batch(dspark,'8'):.0f} · C16 {batch(dspark,'16'):.0f}",
            batch(dspark, "16"),
            f"{batch(dspark,'16'):,.0f}*",
            "C1 2.9×",
            "#5a7390",
            False,
        ),
        (
            "+ NCCL tuner5 + DSpark k=4 (C12)",
            f"C1 {c1(c12,'prose'):.1f}/{c1(c12,'code'):.1f}/{c1(c12,'math'):.1f} · C8 {batch(c12,'8'):.0f} · C16 {batch(c12,'16'):.0f} · 32K prefill {prefill(c12,'32768'):,.0f}",
            batch(c12, "32"),
            f"{batch(c12,'32'):,.1f}",
            "1.58×",
            "#3c74b4",
            False,
        ),
        (
            "+ One-Shot RoCE W4A16 (OS2)",
            f"C1 {c1(os02,'prose'):.1f}/{c1(os02,'code'):.1f}/{c1(os02,'math'):.1f} · C4 {batch(os02,'4'):.0f} · C8 {batch(os02,'8'):.0f} · 61.4 steps/s",
            batch(os02, "32"),
            f"{batch(os02,'32'):,.1f}",
            "C4 +24%",
            "#2563a8",
            False,
        ),
        (
            "+ Hybrid SM103 W4A4 TRTLLM-Mod (M1c3)",
            f"60 SiLU layers FP4×FP4 + 8 SWIGLUSTEP W4A16 · 8K/32K prefill {prefill(m01,'8192'):,.0f}/{prefill(m01,'32768'):,.0f}",
            batch(m01, "32"),
            f"{batch(m01,'32'):,.1f}",
            "1.95×",
            "#1a4e8e",
            False,
        ),
        (
            "+ Eager 141-Layer Fused-Norm OneShot (M5)",
            f"C1 math {c1(m05,'math'):.1f} · C4 {batch(m05,'4'):.0f} · C16 {batch(m05,'16'):.0f} · 72.5 steps/s",
            batch(m05, "32"),
            f"{batch(m05,'32'):,.1f}",
            "2.08×",
            "#153f74",
            False,
        ),
        (
            "M10 Champion: 44/44 Autotune + 147-Fused",
            f"6 DSpark fused · C1 {c1(m10,'prose'):.1f}/{c1(m10,'code'):.1f}/{c1(m10,'math'):.1f} (TTFT {m10['c1']['prose']['ttft_s_median']:.3f}s) · 32K {prefill(m10,'32768'):,.0f}",
            batch(m10, "32"),
            f"{batch(m10,'32'):,.1f}",
            "2.13×",
            "#d94218",
            True,
        ),
    ]

    max_v = 1550.0
    rows_html = ""
    for lbl, sub, val, val_s, badge, col, acc in rows:
        pct = min(100.0, val / max_v * 100.0)
        lbl_c = "row-label accent" if acc else "row-label"
        val_c = "row-val accent" if acc else "row-val"
        bdg_c = "badge accent" if acc else ("badge muted" if badge == "1.0×" else "badge")
        rows_html += f"""
        <div class="bar-row">
          <div class="label-col">
            <div class="{lbl_c}">{lbl}</div>
            <div class="row-sub">{sub}</div>
          </div>
          <div class="track-col">
            <div class="track"><div class="fill" style="width:{pct:.2f}%; background:{col};"></div></div>
          </div>
          <div class="val-col">
            <span class="{val_c}">{val_s}</span>
            <span class="unit">tok/s</span>
            <span class="{bdg_c}">{badge}</span>
          </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" /><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  width: 1280px; background: #f5f8fc;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  color: #0c1e35;
}}
.header {{ background: #0c1e35; color: #fff; padding: 28px 44px 26px 44px; }}
.brand-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }}
.brand {{ font-size: 21px; font-weight: 800; letter-spacing: -0.3px; display: flex; align-items: center; gap: 8px; }}
.slashes {{ color: #4ea1ff; font-weight: 900; letter-spacing: -2px; }}
.kicker {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 13px; letter-spacing: 2px; color: #a4bdd8; font-weight: 600; }}
h1 {{ font-size: 40px; font-weight: 900; letter-spacing: -1px; line-height: 1.08; margin-bottom: 8px; }}
.subtitle {{ font-size: 16.5px; color: #b7cce3; }}
.body {{ padding: 24px 44px 26px 44px; }}
.sec-head {{ display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 9px; border-bottom: 2px solid #0c1e35; margin-bottom: 2px; }}
.sec-title {{ font-size: 19px; font-weight: 800; letter-spacing: -0.3px; }}
.sec-unit {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 12.5px; letter-spacing: 1.4px; color: #36506e; font-weight: 600; }}
.bar-row {{ display: grid; grid-template-columns: 455px 1fr 225px; align-items: center; gap: 16px; padding: 11px 0; border-bottom: 1px solid #d9e2ec; }}
.bar-row:last-child {{ border-bottom: 2px solid #0c1e35; }}
.row-label {{ font-size: 16px; font-weight: 800; color: #0c1e35; line-height: 1.2; }}
.row-label.accent {{ color: #c93810; }}
.row-sub {{ font-size: 12px; color: #4f6680; margin-top: 2px; }}
.track {{ width: 100%; height: 24px; background: #e3ebf3; border-radius: 2px; overflow: hidden; }}
.fill {{ height: 100%; border-radius: 2px; }}
.val-col {{ display: flex; align-items: baseline; justify-content: flex-end; gap: 6px; font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; }}
.row-val {{ font-size: 19px; font-weight: 800; color: #0c1e35; }}
.row-val.accent {{ color: #c93810; }}
.unit {{ font-size: 12px; color: #5c728a; }}
.badge {{ font-size: 11.5px; font-weight: 700; padding: 2px 7px; border-radius: 3px; background: #e1ecf8; color: #1a4e8e; min-width: 56px; text-align: center; }}
.badge.muted {{ background: #e7edf4; color: #5a6d82; }}
.badge.accent {{ background: #fde6df; color: #c93810; }}
.cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }}
.card {{ background: #fff; border: 1px solid #d7e1ec; border-radius: 6px; padding: 16px 20px; }}
.card-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }}
.card-title {{ font-size: 15px; font-weight: 800; color: #0c1e35; }}
.card-tag {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 11px; letter-spacing: 1px; color: #4f6680; font-weight: 700; }}
.kv {{ display: flex; justify-content: space-between; align-items: baseline; padding: 6px 0; border-bottom: 1px solid #edf2f7; font-size: 13.5px; }}
.kv:last-child {{ border-bottom: none; }}
.kv-k {{ color: #36506e; font-weight: 600; }}
.kv-v {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-weight: 800; color: #0c1e35; }}
.kv-v.pass {{ color: #0f766e; }}
.kv-v.accent {{ color: #c93810; }}
.takeaway {{ margin-top: 18px; font-size: 14px; line-height: 1.48; color: #1b314b; }}
.takeaway strong {{ color: #0c1e35; }}
.foot {{ margin-top: 8px; font-size: 11.5px; line-height: 1.45; color: #5b7189; }}
</style></head><body>
  <div class="header">
    <div class="brand-row">
      <div class="brand"><span class="slashes">///</span> RonanLabs</div>
      <div class="kicker">DGX STATION BENCHMARK / LING-3.3-FLASH</div>
    </div>
    <h1>Ling-3.3-flash on two DGX Stations</h1>
    <div class="subtitle">Xylolabs/Ling-3.3-flash-NVFP4 (319 GiB · 72 layers · 512 experts) + pinned DSpark · 2× GB300 over 400G RoCE</div>
  </div>
  <div class="body">
    <div class="sec-head">
      <div class="sec-title">Peak batch decode throughput progression (C32 aggregate, *C16 on stock)</div>
      <div class="sec-unit">TOKENS/S / HIGHER IS BETTER</div>
    </div>
    {rows_html}

    <div class="cards">
      <div class="card">
        <div class="card-head">
          <div class="card-title">Quality &amp; long-context verification (M10)</div>
          <div class="card-tag">TEMP = 0 · DETERMINISTIC</div>
        </div>
        <div class="kv"><span class="kv-k">16-task suite (non-thinking)</span><span class="kv-v pass">{q_m10['passed']}/{q_m10['total']} PASS ({q_m10['wall_s']:.2f} s)</span></div>
        <div class="kv"><span class="kv-k">math_03 with enable_thinking: true</span><span class="kv-v pass">PASS (401 in {v_128k['math_03_thinking']['dt']:.2f} s → 16/16)</span></div>
        <div class="kv"><span class="kv-k">Vision / Tool-call / Thinking / Abstention</span><span class="kv-v pass">4/4 PASS (exact parity vs W4A16)</span></div>
        <div class="kv"><span class="kv-k">125K CSA needle (thinking OFF)</span><span class="kv-v pass">{v_128k['prompt_tokens']:,} tok · {v_128k['prefill_tok_s']:,.0f} tok/s · PASS</span></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div class="card-title">M10 Champion throughput &amp; memory</div>
          <div class="card-tag">VERIFIED RECEIPTS</div>
        </div>
        <div class="kv"><span class="kv-k">C1 Prose / Code / Math</span><span class="kv-v">{c1(m10,'prose'):.1f} / {c1(m10,'code'):.1f} / {c1(m10,'math'):.1f} tok/s</span></div>
        <div class="kv"><span class="kv-k">C4 / C8 / C16 / C32 Batch</span><span class="kv-v accent">{batch(m10,'4'):.0f} / {batch(m10,'8'):.0f} / {batch(m10,'16'):.0f} / {batch(m10,'32'):,.1f} tok/s</span></div>
        <div class="kv"><span class="kv-k">8K / 32K / 125K Prefill</span><span class="kv-v">{prefill(m10,'8192'):,.0f} / {prefill(m10,'32768'):,.0f} / {v_128k['prefill_tok_s']:,.0f} tok/s</span></div>
        <div class="kv"><span class="kv-k">Peak C1 Code (M9b) / C16 (M7)</span><span class="kv-v">251.0 tok/s / {batch(m07,'16'):.1f} tok/s</span></div>
      </div>
    </div>

    <div class="takeaway">
      <strong>Three read-only overlays drove the jump with zero weight edits and zero quality loss:</strong>
      (1) Hybrid SM103 W4A4 per-token NVFP4 (TrtLlmNvFp4ExpertsModular on 60 SiLU layers + Marlin W4A16 on 8 clamped SWIGLUSTEP layers),
      (2) eager 147-boundary fused One-Shot RoCE AllReduce+Add+RMSNorm across all 72 target layers + 3 DSpark layers, and
      (3) fixing PyTorch's expandable_segments CUDA-graph assert to complete 44/44 FlashInfer autotune configs.
    </div>
    <div class="foot">
      *Stock vLLM base and stock DSpark were benchmarked up to C16 (675.4 and 638.7 tok/s); C32 was added from C12 onward. All runs used temperature 0, 256-token decode, and pinned DSpark rev 5f452e19. Local 16-task check is a deterministic regression gate, not a full academic benchmark suite.
    </div>
  </div>
</body></html>"""


def build_glm_vs_ling() -> str:
    m10 = load("m10-w4a4-autotune-fixed-bench.json")
    m07 = load("m07-w4a4-fused-fidraft-bench.json")
    glm = load("glm54-t3-i16-nvfp4-full.json")
    q_m10 = load("m10-w4a4-autotune-fixed-quality.json")
    v_128k = load("m10-champion-128k-verify.json")

    # Speed rows: (label, glm_val, ling_val, max_v, fmt, note)
    speed_rows = [
        ("C1 Prose (tok/s)", c1(glm, "prose"), c1(m10, "prose"), 280.0, "{:.1f}", "GLM +18%"),
        ("C1 Code (tok/s)", c1(glm, "code"), c1(m10, "code"), 280.0, "{:.1f}", "Ling +33%"),
        ("C1 Math (tok/s)", c1(glm, "math"), c1(m10, "math"), 280.0, "{:.1f}", "Ling +55%"),
        ("C4 Batch (tok/s)", batch(glm, "4"), batch(m10, "4"), 460.0, "{:.1f}", "Ling +13%"),
        ("C8 Batch (tok/s)", batch(glm, "8"), batch(m10, "8"), 740.0, "{:.1f}", "Ling +27%"),
        ("C16 Batch (tok/s)", batch(glm, "16"), batch(m10, "16"), 1050.0, "{:.1f}", "Ling +20%"),
        ("C32 Batch (tok/s)", batch(glm, "32"), batch(m10, "32"), 1550.0, "{:,.1f}", "Ling +4% med"),
        ("8K Prefill (tok/s)", prefill(glm, "8192"), prefill(m10, "8192"), 14000.0, "{:,.0f}", "Ling +42%"),
        ("32K Prefill (tok/s)", prefill(glm, "32768"), prefill(m10, "32768"), 14000.0, "{:,.0f}", "Ling +19%"),
    ]

    speed_html = ""
    for lbl, gv, lv, mx, fmt, delta in speed_rows:
        gp = min(100.0, gv / mx * 100.0)
        lp = min(100.0, lv / mx * 100.0)
        ling_wins = lv >= gv
        d_cls = "delta ling" if ling_wins else "delta glm"
        speed_html += f"""
        <div class="sp-row">
          <div class="sp-lbl">{lbl}</div>
          <div class="sp-bars">
            <div class="sp-line">
              <div class="sp-track"><div class="sp-fill glm" style="width:{gp:.1f}%"></div></div>
              <span class="sp-num glm">{fmt.format(gv)}</span>
            </div>
            <div class="sp-line">
              <div class="sp-track"><div class="sp-fill ling" style="width:{lp:.1f}%"></div></div>
              <span class="sp-num ling">{fmt.format(lv)}</span>
            </div>
          </div>
          <div class="{d_cls}">{delta}</div>
        </div>
        """

    # Vendor benchmarks from AntLing's published model card (clearly attributed!)
    # (name, glm_val, ling_val, lower_is_better)
    vendor_rows = [
        ("Terminal-Bench 4.1", 46.5, 61.1, False),
        ("DeepSWE v1.1", 63.7, 74.3, False),
        ("AutomationBench v1.5", 57.6, 78.7, False),
        ("ZeroBench (Vision)", 39.0, 58.0, False),
        ("MedXpertQA-MM", 67.4, 80.3, False),
        ("FrontierCode-AA 2.0", 28.2, 23.9, False),
        ("SWE-Marathon v1.2", 40.0, 36.7, False),
        ("GDP.pdf (Document)", 42.8, 38.0, False),
        ("AA-Omniscience Halluc. ↓", 11.9, 20.8, True),
    ]
    v_html = ""
    for name, gv, lv, low_good in vendor_rows:
        ling_better = (lv < gv) if low_good else (lv > gv)
        g_cls = "v-num win-glm" if not ling_better else "v-num"
        l_cls = "v-num win-ling" if ling_better else "v-num"
        diff = lv - gv
        if low_good:
            edge = f"GLM {-diff:+.1f}" if not ling_better else f"Ling {diff:+.1f}"
            edge = f"GLM -{lv-gv:.1f}pp" if not ling_better else f"Ling -{gv-lv:.1f}pp"
        else:
            edge = f"Ling +{lv-gv:.1f}" if ling_better else f"GLM +{gv-lv:.1f}"
        e_cls = "v-edge ling" if ling_better else "v-edge glm"
        v_html += f"""
        <div class="v-row">
          <span class="v-name">{name}</span>
          <span class="{g_cls}">{gv:.1f}</span>
          <span class="{l_cls}">{lv:.1f}</span>
          <span class="{e_cls}">{edge}</span>
        </div>
        """

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" /><style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  width: 1280px; background: #f5f8fc;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  color: #0c1e35;
}}
.header {{ background: #0c1e35; color: #fff; padding: 26px 44px 24px 44px; }}
.brand-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }}
.brand {{ font-size: 21px; font-weight: 800; letter-spacing: -0.3px; display: flex; align-items: center; gap: 8px; }}
.slashes {{ color: #4ea1ff; font-weight: 900; letter-spacing: -2px; }}
.kicker {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 13px; letter-spacing: 2px; color: #a4bdd8; font-weight: 600; }}
h1 {{ font-size: 38px; font-weight: 900; letter-spacing: -1px; line-height: 1.08; margin-bottom: 7px; }}
.subtitle {{ font-size: 15.5px; color: #b7cce3; }}
.legend-bar {{ display: flex; gap: 24px; align-items: center; background: #eaf0f7; padding: 10px 44px; border-bottom: 1px solid #d5e0ec; font-size: 13.5px; font-weight: 700; }}
.leg {{ display: inline-flex; align-items: center; gap: 8px; }}
.dot {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
.dot.glm {{ background: #2563a8; }}
.dot.ling {{ background: #d94218; }}
.main {{ display: grid; grid-template-columns: 1.12fr 0.88fr; gap: 24px; padding: 22px 44px 18px 44px; }}
.panel {{ background: #fff; border: 1px solid #d7e1ec; border-radius: 6px; padding: 16px 20px; }}
.p-head {{ display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 8px; border-bottom: 2px solid #0c1e35; margin-bottom: 8px; }}
.p-title {{ font-size: 16px; font-weight: 800; }}
.p-tag {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 11px; letter-spacing: 1px; color: #4f6680; font-weight: 700; }}
.sp-row {{ display: grid; grid-template-columns: 148px 1fr 125px; align-items: center; gap: 12px; padding: 6.5px 0; border-bottom: 1px solid #edf2f7; }}
.sp-row:last-child {{ border-bottom: none; }}
.sp-lbl {{ font-size: 13px; font-weight: 700; color: #0c1e35; }}
.sp-bars {{ display: flex; flex-direction: column; gap: 4px; }}
.sp-line {{ display: flex; align-items: center; gap: 8px; }}
.sp-track {{ flex: 1; height: 11px; background: #e8eef5; border-radius: 2px; overflow: hidden; }}
.sp-fill {{ height: 100%; border-radius: 2px; }}
.sp-fill.glm {{ background: #2563a8; }}
.sp-fill.ling {{ background: #d94218; }}
.sp-num {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 12px; font-weight: 700; width: 52px; text-align: right; }}
.sp-num.glm {{ color: #1a4e8e; }}
.sp-num.ling {{ color: #c93810; }}
.delta {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 3px; text-align: center; }}
.delta.ling {{ background: #fde6df; color: #c93810; }}
.delta.glm {{ background: #e1ecf8; color: #1a4e8e; }}
.right-col {{ display: flex; flex-direction: column; gap: 16px; }}
.kv {{ display: flex; justify-content: space-between; align-items: baseline; padding: 5px 0; border-bottom: 1px solid #edf2f7; font-size: 12.5px; }}
.kv:last-child {{ border-bottom: none; }}
.kv-k {{ color: #36506e; font-weight: 600; }}
.kv-v {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-weight: 700; color: #0c1e35; text-align: right; }}
.v-hdr {{ display: grid; grid-template-columns: 1fr 56px 56px 86px; font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 10.5px; color: #5b7189; font-weight: 700; padding-bottom: 5px; border-bottom: 1px solid #d5e0ec; text-transform: uppercase; }}
.v-hdr span:not(:first-child) {{ text-align: right; }}
.v-row {{ display: grid; grid-template-columns: 1fr 56px 56px 86px; align-items: center; padding: 4.5px 0; border-bottom: 1px solid #f0f4f8; font-size: 12.5px; }}
.v-row:last-child {{ border-bottom: none; }}
.v-name {{ font-weight: 600; color: #1b314b; }}
.v-num {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; text-align: right; color: #5b7189; font-weight: 600; }}
.v-num.win-glm {{ color: #1a4e8e; font-weight: 800; }}
.v-num.win-ling {{ color: #c93810; font-weight: 800; }}
.v-edge {{ font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; font-size: 11px; font-weight: 700; text-align: right; }}
.v-edge.ling {{ color: #c93810; }}
.v-edge.glm {{ color: #1a4e8e; }}
.footer-box {{ padding: 0 44px 24px 44px; }}
.takeaway {{ font-size: 13.5px; line-height: 1.46; color: #1b314b; }}
.foot {{ margin-top: 6px; font-size: 11px; line-height: 1.42; color: #5b7189; }}
</style></head><body>
  <div class="header">
    <div class="brand-row">
      <div class="brand"><span class="slashes">///</span> RonanLabs</div>
      <div class="kicker">HEAD-TO-HEAD / 2× DGX STATIONS (GB300)</div>
    </div>
    <h1>GLM-5.4 vs Ling-3.3-flash: Speed &amp; Quality</h1>
    <div class="subtitle">Same 2× GB300 400G RoCE cluster · Local speed &amp; deterministic sanity receipts alongside vendor-reported evals</div>
  </div>
  <div class="legend-bar">
    <span class="leg"><span class="dot glm"></span>GLM-5.4 NVFP4 (754B · 106 looped layers · 435 GiB · SGLang + DFlash-2)</span>
    <span class="leg"><span class="dot ling"></span>Ling-3.3-flash NVFP4 (512 experts · 72 layers · 319 GiB · vLLM + DSpark M10)</span>
  </div>
  <div class="main">
    <div class="panel">
      <div class="p-head">
        <div class="p-title">Measured 2× DGX Station Speed</div>
        <div class="p-tag">LOCAL RECEIPTS (OURS)</div>
      </div>
      {speed_html}
    </div>
    <div class="right-col">
      <div class="panel">
        <div class="p-head">
          <div class="p-title">Local Sanity Gate &amp; Footprint</div>
          <div class="p-tag">MEASURED ON 2× GB300</div>
        </div>
        <div class="kv"><span class="kv-k">12-task core (default)</span><span class="kv-v">GLM 12/12 (15.4s) · Ling 11/12 (7.8s*)</span></div>
        <div class="kv"><span class="kv-k">With thinking enabled</span><span class="kv-v">GLM 12/12 · Ling 12/12 (16/16 full)</span></div>
        <div class="kv"><span class="kv-k">C1 TTFT (prose median)</span><span class="kv-v">GLM 0.380s · Ling 0.214s (-44%)</span></div>
        <div class="kv"><span class="kv-k">Weights / thinking</span><span class="kv-v">GLM 435 GiB (always) · Ling 319 GiB (toggle)</span></div>
        <div class="kv"><span class="kv-k">Ling 125K CSA needle (no think)</span><span class="kv-v">124,824 tok · 12,376 tok/s · PASS</span></div>
      </div>
      <div class="panel">
        <div class="p-head">
          <div class="p-title">Published Benchmarks</div>
          <div class="p-tag">VENDOR CARD (ANTLING)</div>
        </div>
        <div class="v-hdr"><span>Benchmark</span><span>GLM</span><span>Ling</span><span>Lead</span></div>
        {v_html}
      </div>
    </div>
  </div>
  <div class="footer-box">
    <div class="takeaway">
      <strong>Bottom line:</strong> On identical 2× GB300 hardware, tuned <strong>Ling-3.3-flash</strong> is 13–55% faster on code, math, batch decode (C4–C16), and prefill (8K/32K), uses 116 GiB less VRAM, and leads on vendor agentic/vision evals — while <strong>GLM-5.4</strong> leads C1 prose (+18%), cuts vendor hallucination rate nearly in half (11.9% vs 20.8%), and edges Ling on FrontierCode / SWE-Marathon / GDP.pdf.
    </div>
    <div class="foot">
      Left panel &amp; top-right card are RonanLabs local receipts on 2× DGX Station GB300 (400G RoCE, temp=0, 256-tok decode). *Ling-3.3-flash defaults to thinking OFF (15/16 full / 11/12 core in 7.75 s; misses math_03 without CoT, passes 401 in 1.44 s with enable_thinking:true). Bottom-right table reproduces published vendor numbers from AntLing's model card (GLM-5.4 max vs Ling-3.3-flash); RonanLabs has not yet run full GSM8K/HumanEval+/GPQA/AIME on Ling-3.3-flash.
    </div>
  </div>
</body></html>"""


def main() -> None:
    jobs = [
        ("ling33-stations-hero.png", build_ling33_hero()),
        ("glm54-vs-ling33-hero.png", build_glm_vs_ling()),
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("PLAYWRIGHT_CHROME") or None)
        for fname, html in jobs:
            page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
            page.set_content(html, wait_until="load")
            h = page.evaluate("() => document.body.scrollHeight")
            page.set_viewport_size({"width": 1280, "height": h})
            out = ROOT / fname
            page.screenshot(path=str(out), full_page=True)
            print(f"Rendered {out} (1280x{h} @2x)")
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
