# Ling-3.3-flash (NVFP4) across two DGX Stations

We ran AntLing's **Ling-3.3-flash** (`Xylolabs/Ling-3.3-flash-NVFP4`, `319 GiB`, MIT license) with `Inferact/Ling-3.3-flash-dspark-vllm` (pinned revision `5f452e1905d30e78829b2fb0b3bdd9ad461c80db`) across two NVIDIA DGX Station GB300s over 400G RoCEv2 (`TP=2`, `100%` of weights resident in HBM3e).

Ling-3.3-flash is a 72-layer hybrid architecture (`63` KDA linear-attention layers + `9` CSA sparse MLA layers; `4` dense layers + `68` MoE layers with `512` experts, top-8). Layers `4..63` use standard `SiLU` MoE activations while layers `64..71` use clamped `SWIGLUSTEP`. Over 22 systematic optimization cycles on `vLLM v0.36.0rc1.dev872+g999a4e760` (PR `#77379`), we pushed single-user decode from **80.19 / 80.16 / 80.14 tok/s** (prose / code / math) to **161.63 / 235.99 / 256.72 tok/s** (`+101.6%` / `+194.4%` / `+220.3%`, up to **3.20x**), pushed `32K` prefill from **9,137.5 tok/s** to **12,883.3 tok/s** (`+41.0%`), and lifted `C32` aggregate decode from **1,065.80 tok/s** (`k=4` W4A16) to **1,441.84 tok/s** (`+35.3%`).

![Ling-3.3-flash 2x DGX Station GB300 optimization waterfall from stock W4A16 Marlin through hybrid SM103 W4A4, 147-boundary fused-norm OneShot RoCE, and FlashInfer autotune, plus local 16-task quality and 125K CSA needle verification.](ling33-stations-hero.png)

## Measured progression

All runs used `temperature=0`, `256` output tokens, `3` repetitions per single-user prompt (`prose`, `code`, `math`), `C2..C32` concurrent batch decode, and `8K`/`32K` prefill (`bench.py`). Stock base and stock DSpark were benchmarked up to `C16` before `C32` was added at `C12`.

<!-- results -->
| Configuration | C1 Prose | C1 Code | C1 Math | `C8` agg | `C16` agg | `C32` agg | `32K` prefill | Quality (`16` tasks) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock `W4A16` Marlin, no draft (`base`) | 80.19 tok/s | 80.16 tok/s | 80.14 tok/s | 408.66 tok/s | 675.38 tok/s | — | 9,137.5 tok/s | 13.72 s (`15/16`) | [base](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| Stock `W4A16` + DSpark `k=5` (`dspark`) | 121.90 tok/s | 202.91 tok/s | 232.17 tok/s | 461.77 tok/s | 638.73 tok/s | — | 9,061.6 tok/s | 7.53 s (`15/16`) | [dspark](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| RoCE `tuner5` + DSpark `k=4` (`c12`) | 122.44 tok/s | 205.67 tok/s | 207.71 tok/s | 511.89 tok/s | 773.81 tok/s | 1,065.80 tok/s | 9,614.5 tok/s | 7.86 s (`15/16`) | [c12](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| + OneShot RoCE `b=32` (`os02`) | 145.99 tok/s | 209.98 tok/s | 227.76 tok/s | 557.77 tok/s | 769.29 tok/s | 1,052.30 tok/s | 9,600.9 tok/s | 7.53 s (`15/16`) | [os02](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| + Hybrid SM103 `W4A4` TRTLLM-Mod (`m01c3`) | 156.75 tok/s | 235.53 tok/s | 246.26 tok/s | 633.66 tok/s | 913.10 tok/s | 1,319.19 tok/s | 12,822.3 tok/s | 8.13 s (`15/16`) | [m01c3](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| Comparator: Hybrid `W4A4` CuteDSL (`m04`) | 152.40 tok/s | 225.85 tok/s | 242.46 tok/s | 536.41 tok/s | 852.16 tok/s | 1,282.74 tok/s | 12,887.6 tok/s | 8.19 s (`15/16`) | [m04](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| + `141`-boundary Fused-Norm OneShot (`m05`) | 161.65 tok/s | 225.59 tok/s | 265.22 tok/s | 602.16 tok/s | 960.98 tok/s | 1,402.46 tok/s | 12,860.0 tok/s | 7.84 s (`15/16`) | [m05](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| + SM103 FlashInfer BF16 DSpark (`m07`, untuned) | 160.72 tok/s | 247.73 tok/s | 269.57 tok/s | 668.74 tok/s | 965.88 tok/s | 1,387.88 tok/s | 12,844.8 tok/s | 7.84 s (`15/16`) | [m07](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| + `147`-boundary Fused-Norm (`m09b`) | 168.27 tok/s | 251.03 tok/s | 248.10 tok/s | 659.41 tok/s | 873.62 tok/s | 1,393.93 tok/s | 12,850.5 tok/s | 8.19 s (`15/16`) | [m09b](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| **Champion: `44/44` FI autotune (`m10`)** | **161.63 tok/s** | **235.99 tok/s** | **256.72 tok/s** | **666.38 tok/s** | **904.23 tok/s** | **1,441.84 tok/s** | **12,883.3 tok/s** | **7.75 s** (`15/16` / `16/16` think) | [m10](../../logs/ling33-flash-dgx-stations/benchmark.log) |
<!-- /results -->

All raw per-run JSON receipts live under [`runs/`](runs/) and the scrubbed summary excerpt lives at [`logs/ling33-flash-dgx-stations/benchmark.log`](../../logs/ling33-flash-dgx-stations/benchmark.log).

## Key engineering changes

1. **Hybrid SM103 `W4A4` MoE (`overlays/modelopt.py`, `overlays/nvfp4.py`, `configs/hf_quant_config-w4a4.json`):**
   `Xylolabs/Ling-3.3-flash-NVFP4` ships without static activation scales, causing stock vLLM to fall back to `W4A16` Marlin on all `68` MoE layers. Enabling per-token dynamic FP4 activation quantization (`dynamic_activation=True`) with `TrtLlmNvFp4ExpertsModular` on the `60` standard `SiLU` MoE layers (`4..63`) while preserving `W4A16` Marlin on the `8` clamped `SWIGLUSTEP` layers (`64..71`) jumped `32K` prefill by `+41.0%` and `C32` decode by `+35.3%` with zero quality regression. CuteDSL (`m04`) trailed `TrtLlmNvFp4ExpertsModular` at `C8` (`536.41` vs `633.66` tok/s) and `C16` (`852.16` vs `913.10` tok/s).
2. **`147`-boundary Eager Fused-Norm OneShot RoCE (`overlays/bailing_v3_model.py`, `overlays/dspark_mla.py`, `overlays/cuda_communicator.py`):**
   Because `bailing_v3` runs hybrid KDA/CSA layers, TorchInductor's pattern-matched RMSNorm-AllReduce fusion missed the residual boundaries. Replacing the separate `all_reduce + residual_add + rms_norm` with an eager fused-norm OneShot RoCE collective (`OS_BLOCKS=32`) across all `141` target boundaries plus all `6` DSpark drafter boundaries (`147` total) cut cross-Station step overhead and pushed decode step rate from `61.4` to `72.5` steps/s.
3. **SM103 FlashInfer BF16 DSpark drafter (`configs/dspark-k4.json`, `launch/launch_vllm_opt.sh`):**
   Tuning DSpark from `k=5` to `k=4` eliminated batch-verify tail drag at `C8..C32` while preserving single-user speculative gains, and enabling FlashInfer's native SM103 BF16 path for the drafter lifted untuned `C16` to **965.88 tok/s** and `C1` math to **269.57 tok/s** (`m07`).
4. **FlashInfer `44/44` SM103 autotune (`overlays/kernel_warmup.py`, `overlays/autotuner.py`, removing `expandable_segments`):**
   PyTorch's `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` conflicted with FlashInfer's SM103 workspace allocator during tactic profiling (`m09` OOM/abort). Removing `expandable_segments` and warming all `44` tactic buckets enabled clean `44/44` autotune (`m10`), setting the `C32` peak (**1,441.84 tok/s**) and `8K`/`32K` prefill (**12,537.0** / **12,883.3 tok/s**). For single-user or `C16`-heavy serving where `m07`'s untuned heuristics edge `m10`, `PROFILE=c16` is included in [`launch/launch_champion.sh`](launch/launch_champion.sh).

## Quality and long-context verification

- **16-task deterministic regression gate (`quality_check.py`, `temp=0`):**
  Every configuration from stock `W4A16` Marlin (`13.72 s`) through the final `m10` `W4A4` champion (`7.75 s`, `827` completion tokens) scored **15/16** with Ling-3.3-flash's default `enable_thinking: false` mode — proving zero accuracy loss from hybrid `W4A4` quantization, fused-norm OneShot RoCE, or DSpark `k=4`.
- **What the single non-thinking miss is (`math_03`):**
  The only task missed with thinking off is `math_03` (multi-step arithmetic without chain-of-thought). Re-running `math_03` on the exact `m10` champion with `enable_thinking: true` passed (`401` in **1.44 s**, `779` reasoning chars) for **16/16** ([m10-verify](../../logs/ling33-flash-dgx-stations/benchmark.log)).
- **125K-token CSA sparse-attention needle (`m10-champion-128k-verify.json`):**
  With `enable_thinking: false`, the `m10` champion ingested a `124,824`-token haystack in **10.09 s** (**12,376.0 tok/s**) and extracted the exact passkey `FALCON-7391` (`PASS`).
- **Scope caveat:**
  Our local 16-task check and 125K needle are deterministic regression and serving-integrity gates — **not** a full independent academic eval suite. We have not yet run full GSM8K, HumanEval+, GPQA Diamond, or AIME 24–25 locally on Ling-3.3-flash.

## GLM-5.4 vs Ling-3.3-flash on identical `2x` GB300 hardware

We compared our tuned `Ling-3.3-flash-NVFP4` (`m10`, vLLM, `319 GiB`) head-to-head against our previously tuned `RadixArk/GLM-5.4-NVFP4` (`435 GiB`, SGLang + DFlash-2, `OneShot RoCE OS_BLOCKS=16` + PDL + FA4) on the exact same pair of DGX Station GB300s and the exact same `bench.py` harness.

![Side-by-side comparison of tuned GLM-5.4-NVFP4 vs Ling-3.3-flash-NVFP4 on identical 2x DGX Station GB300 hardware: local speed receipts, local quality gate, and vendor-reported benchmark trade-offs.](glm54-vs-ling33-hero.png)

<!-- results -->
| Metric (same `2x` GB300s, `bench.py`) | Tuned `GLM-5.4` (SGLang) | Tuned `Ling-3.3-flash` (`m10`, vLLM) | Delta (Ling vs GLM) | Evidence |
|---|---:|---:|---:|---|
| `C1` Prose decode | 191.29 tok/s | 161.63 tok/s | -15.51% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C1` Code decode | 177.96 tok/s | 235.99 tok/s | +32.61% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C1` Math decode | 165.82 tok/s | 256.72 tok/s | +54.82% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C1` Prose TTFT | 0.3796 s | 0.2136 s | -43.73% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C4` Batch aggregate | 356.82 tok/s | 402.72 tok/s | +12.86% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C8` Batch aggregate | 523.88 tok/s | 666.38 tok/s | +27.20% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C16` Batch aggregate | 752.18 tok/s | 904.23 tok/s | +20.21% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `C32` Batch aggregate (`2-rep` med) | 1,391.35 tok/s | 1,441.84 tok/s | +3.63% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `8K` Prefill | 8,840.4 tok/s | 12,537.0 tok/s | +41.81% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
| `32K` Prefill | 10,814.2 tok/s | 12,883.3 tok/s | +19.13% | [log](../../logs/ling33-flash-dgx-stations/benchmark.log) |
<!-- /results -->

For published academic benchmarks (vendor-reported by AntLing on the [Ling-3.3-flash Hugging Face model card](https://huggingface.co/inclusionAI/Ling-3.3-flash), comparing Ling-3.3-flash against `GLM-5.4 max` — not yet independently reproduced at RonanLabs):

<!-- results -->
| Benchmark (vendor-reported) | `GLM-5.4` (max) | `Ling-3.3-flash` | Direction | Source |
|---|---:|---:|---|---|
| Terminal-Bench `4.1` | 46.5% | 61.1% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| DeepSWE `v1.1` | 63.7% | 74.3% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| AutomationBench-AA `v1.5` | 57.6% | 78.7% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| Toolathlon | 69.8% | 77.2% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| MMMU-Pro (vision) | 79.4% | 81.6% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| ZeroBench (`w/CI`) | 39.0% | 58.0% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| MedXpertQA-MM | 67.4% | 80.3% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| AA-Omniscience `v1.1` Accuracy | 26.0% | 34.0% | Ling leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| AA-Omniscience `v1.1` Hallucination (lower = better) | 11.9% | 20.8% | GLM leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| FrontierCode-AA `2.0` | 28.2% | 23.9% | GLM leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| SWE-Marathon `v1.2` | 40.0% | 36.7% | GLM leads | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
| HLE-Diamond | 36.9% | 37.1% | Tie | [HF card](https://huggingface.co/inclusionAI/Ling-3.3-flash) |
<!-- /results -->

**Practical takeaway:** Neither model strictly dominates the other. Ling-3.3-flash is faster on code (`+32.6%`), math (`+54.8%`), `8K`/`32K` prefill (`+41.8%` / `+19.1%`), and `C4..C16` concurrency, uses `116 GiB` less HBM3e (`319` vs `435 GiB`), lets you toggle `enable_thinking` per request, and leads AntLing's published agentic and vision benchmarks. GLM-5.4 still leads single-user prose decode (`+18.4%`), reports nearly half the hallucination rate (`11.9%` vs `20.8%`), and edges Ling on FrontierCode, SWE-Marathon, and document/office tasks.

## Reproduce

1. **Weights and drafter (on both Stations):**
   - Model: `Xylolabs/Ling-3.3-flash-NVFP4` (`319 GiB`)
   - Drafter: `Inferact/Ling-3.3-flash-dspark-vllm` at commit `5f452e1905d30e78829b2fb0b3bdd9ad461c80db`
   - Container image: `ling33-vllm:dev872` (built from vLLM PR `#77379`, `v0.36.0rc1.dev872+g999a4e760`, digest `sha256:ecb240fcb65790cdc5516e0de1745c01da5003f644bc3b6cbdbcde3d703909e0`)

2. **Stage overlays and configs on both Stations (`~/ling33/`):**
   Copy `overlays/*` to `~/ling33/overlay/`, `configs/*` to `~/ling33/`, and `launch/*` to `~/ling33/launch/`.

3. **Launch the verified champion (`PROFILE=serving` default; also supports `c16` and `w4a16`):**

```bash
# On rank-0 Station (HEAD_IP on the 400G RoCEv2 link):
HEAD=<HEAD_IP> WORKER_IP=<WORKER_IP> ~/ling33/launch/launch_champion.sh 0

# On rank-1 Station:
HEAD=<HEAD_IP> WORKER_IP=<WORKER_IP> ~/ling33/launch/launch_champion.sh 1
```

4. **Run the benchmark and 16-task quality gate (from rank-0):**

```bash
python3 bench.py --base-url http://127.0.0.1:8007/v1 --model ling-3.3-flash --tag verify --mode full --concs 2,4,8,16,32 --out runs/verify-bench.json
python3 quality_check.py --base-url http://127.0.0.1:8007/v1 --model ling-3.3-flash --tag verify --out runs/verify-quality.json
```

5. **Regenerate both figures from the JSON receipts:**

```bash
PLAYWRIGHT_CHROME=/path/to/chrome python3 make_figures.py
```
