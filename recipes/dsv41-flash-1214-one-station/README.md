# DeepSeek-V4.1-Flash-1214 on one DGX Station: three engines compared

DeepSeek released `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT, `48` safetensors shards, `476 GiB`) on 2026-12-14.
Before changing any serving stack, we checked the files against the earlier `1017` checkpoint:

- `config.json` and `tokenizer.json` are bit-identical to `1017` (SHA-256 `8be45ce0...` and `c90dfa01...`).
- The tensor key set is unchanged (`0` keys added, `0` removed; `256` tensors moved across shard boundaries).
- The only non-weight changes are `chat_template.jinja` (preserves structured/image blocks inside `tool_result`) and
  `encoding/encoding.py` (adds `_Prompt` / `tokenize_prompt()`).

Because the checkpoint is `476 GiB` and one GB300 has `256,703 MiB` of HBM3e, every single-Station engine splits the
`384` routed experts per layer across two memory tiers. We ran all three working engines back-to-back on the same
Station on 2026-12-14 (and tested stock vLLM UVA, which stalled in autotuning and was abandoned):

1. **TensorFold Fleet v3.6.1 (`1` GB300 only):** native `sm_103a` ARM64 binary with Grace LPDDR5X cold experts over
   NVLink-C2C (`Auto-HotSwap`), `TF_DS_VISION=0`, leaves the RTX PRO 6000 untouched.
2. **vLLM MegaMoE Grace-only (`1` GB300 only):** `vllm/vllm-openai:nightly-af7f9488` with original-el8's
   `mega_peer_hook.py` (`MEGA_PEER=0`, `MEGA_COLD_TRT=1`, `rowmap-mix-v1.json`) and vLLM replay overlay (`vllm#58132`).
   Cold experts stay in Grace memory; the RTX PRO 6000 stays untouched.
3. **vLLM MegaMoE + M3 RTX PRO 6000 Sidecar (`1` GB300 + `1` RTX PRO 6000):** same vLLM image, hook, and map, with
   `MEGA_PEER=2`, `MEGA_COLD_TRT=0`, and original-el8's `/dev/shm` sidecar running `99` of `384` cold experts per layer
   on the RTX PRO 6000 via public `b12x` master `2cc7f66a`.

## Results

Same prompts, same Station, greedy (`temperature=0`, `seed=42`, `max_tokens=256`, `context=65536`), DSpark speculative
decoding enabled on all three engines. TensorFold was also run with `--no-drafts` (`D0`) to check speculative parity.

<!-- results -->
| Metric | TensorFold Fleet v3.6.1 (`1` GB300) | vLLM MegaMoE Grace (`1` GB300) | vLLM M3 + RTX PRO 6000 Sidecar | Receipt |
|---|---|---|---|---|
| Boot time, s | 61 (`12.9` s rank cache read) | 852 (incl. cold autotune) | 58 sidecar + 409 server | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| C1 Code, tok/s | 304.91 | 201.40 | **313.00** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| C1 Chat (run `1` / repeat), tok/s | 240.87 / 240.90 | 160.07 / 160.06 | 232.53 / 244.65 | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| C1 Math, tok/s | 323.17 | 231.36 | **342.74** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Prefill `1,664` + `32` tok, elapsed s | 0.3895 | 0.3559 | **0.2538** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C2 aggregate, tok/s | 364.54 | 229.76 | **396.69** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C4 aggregate, tok/s | 438.46 | 386.36 | **647.29** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C8 aggregate, tok/s | 669.36 | 658.13 | **1,119.00** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C16 aggregate (per-stream median), tok/s | 1,057.97 (66.19) | 948.07 (64.11) | **1,930.88** (126.69) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C32 aggregate (per-stream median), tok/s | (tested to C16) | 1,433.82 (47.57) | **2,927.40** (96.40) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| `3`-tool parallel turn (`1214`), elapsed s | 2.50 | 0.57 | **0.40** | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
<!-- /results -->

### TensorFold DSpark parity (`D1` vs `D0`)

Running TensorFold with `--no-drafts` (`D0`) on the exact same prompts produced identical output hashes on all `5`
greedy checks (`code`, `chat`, `chat_repeat`, `math`, `prefill_2k`).

<!-- results -->
| TensorFold Fleet v3.6.1 (`1` GB300) | `D1` (DSpark on) | `D0` (`--no-drafts`) | Output SHA-256 match | Receipt |
|---|---|---|---|---|
| C1 Code, tok/s | 304.91 | 164.30 | `fd2af98a8aa8a665` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| C1 Chat, tok/s | 240.87 | 168.22 | `db3019e99b26213d` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| C1 Math, tok/s | 323.17 | 167.56 | `7e0678d5b1869920` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Prefill `1,664` + `32` tok, elapsed s | 0.3895 | 0.5127 | `698d412a5d0f4937` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
| Batch C2 / C4 / C8 / C16, tok/s | 364.54 / 438.46 / 669.36 / 1,057.97 | 263.66 / 442.95 / 681.24 / 1,054.80 | | [log](../../logs/dsv41-flash-1214-one-station/one-station-3engines-2026-12-14.log) |
<!-- /results -->

### Reading the numbers

- **One GPU vs two GPUs at single-user interactive speed.** On C1 code, TensorFold on `1` GB300 alone (`304.91` tok/s)
  sits within +2.7% of vLLM M3 using both the GB300 and the RTX PRO 6000 (`313.00` tok/s), while beating vLLM
  Grace-only (`201.40` tok/s) by +51.4%. TensorFold also boots in `61` seconds and leaves the RTX PRO 6000 free for
  other workloads.
- **What the RTX PRO 6000 sidecar adds.** Against vLLM Grace-only on the same image and expert map, moving `99` of `384`
  cold experts per layer onto the RTX PRO 6000 lifts C1 code by +55.4%, C1 math by +48.1%, cuts `1.7K` prefill by
  1.40x, and doubles high-concurrency throughput: 2.04x (+103.7%) at C16 and 2.04x (+104.2%) at C32. Against
  TensorFold, M3 leads by 1.83x at C16 and 1.54x on `1.7K` prefill.
- **Determinism trade-off.** Both single-GPU engines were repeat-exact on greedy C1 chat (`db3019e99b26213d` on
  TensorFold, `9d00f7e8559154ee` on vLLM Grace-only), and TensorFold matched `5` of `5` hashes between `D1` and `D0`.
  vLLM M3 was non-deterministic on greedy C1 chat (`232.53` vs `244.65` tok/s, hashes `da4400e4dedbe184` vs
  `59348cbf350f88b8`; mean 238.59 tok/s). All three engines produced the identical prefill hash (`698d412a5d0f4937`).
- **Parallel tool calling.** All three engines emitted all `3` requested parallel tool calls (`read_file`, `read_file`,
  `run_command`) in a single turn and synthesized the results accurately in turn `2`. On turn `1`, vLLM M3 finished in
  `0.40` s (`22` reasoning tokens), vLLM Grace in `0.57` s (`22` reasoning tokens), and TensorFold in `2.50` s (`71`
  reasoning tokens).
- **Stock vLLM UVA abandoned.** Attempting to boot stock vLLM (`--offload-backend uva --cpu-offload-gb 64`) without
  MegaMoE stalled for over `18` minutes inside FlashInfer's `384`-expert `trtllm_fp4_block_scale_moe` autotuner over
  UVA, and `nightly-af7f9488` has no `--no-enable-flashinfer-autotune` flag. We stopped the run rather than wait
  indefinitely.

## Same-day speedup follow-up

After the initial 3-engine bring-up, we ran four targeted optimization avenues on the same Station (`station-left`,
same `1214` checkpoint). Every number below comes from
[`one-station-speedups-2026-12-14.log`](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log).

### 1. TensorFold `1` GB300 speedups (RTX PRO 6000 idle, `5/5` SHA-256 bit-exact)

Moving the `128` drafter experts into HBM (`TF_DS_HOST_DRAFT_EXPERTS=0`, `70/384` Grace experts), pairing with
`TF_DS_PLAIN_STREAMS=4` (or `8` with a C4 `K=2` cap), `TF_DS_DRAFT_MS=0.35`, `TF_DS_NATIVE_HC=1`, V17 `TF_DS_ROUND_MS`,
and unlocking C32 via `TF_DS_WINDOW=131072` (`32 × 4096` chunk rows, `host_e=76`, `57` s boot, `244.0` GiB VRAM)
lifted every single-GPU concurrency point without touching the RTX PRO 6000:

<!-- results -->
| TensorFold `1` GB300 (`TF_DS_VISION=0`) | Clean warm baseline | Tuned / Speedup build | Gain | SHA-256 parity | Receipt |
|---|---|---|---|---|---|
| C1 Code, tok/s | 347.73 | **365.52** | +5.1% (+19.9% vs init) | `f4d78370c680e65a` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| C1 Chat (run 1 / rep), tok/s | 239.55 / 239.64 | **255.76 / 256.42** | +6.8–7.0% | `db3019e99b26213d` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| C1 Math, tok/s | 361.36 | **384.52** | +6.4% (+19.0% vs init) | `d46e7d9dbdb22912` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C2 aggregate (med), tok/s | 330.51 (189.72) | **384.14** (201.87) | +16.2% | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C4 aggregate (`K=2` cap, med), tok/s | 377.84 (96.84) | **516.06** (133.05) | **+36.6%** | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C8 aggregate (med), tok/s | 643.47 (81.45) | **766.51** (95.88) | **+19.1%** | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C16 aggregate (med), tok/s | 1,040.69 (65.10) | 1,039.25 (65.01) | flat | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C32 aggregate (`TF_DS_WINDOW=131072`), tok/s | (unsupported at 64K) | **1,347.81** (42.19) | **+29.5% vs C16** | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Split-prefill `22,987` tok (V16/V15/RT=4), s | 3.7689 (`6,099` tok/s) | **3.5575** (`6,462` tok/s) | **+5.9%** | `e300eb9edee3df79` (exact) | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Warm `3`-tool parallel turn, s | 2.50 (cold) | **0.51–0.54** (warm) | 4.6x | | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
<!-- /results -->

- **Why the initial `2.50` s tool-call outlier vanished:** Cold turn 1 was `1.975` s cold TTFT + `0.524` s decode
  (`336` tok/s). Warm 3-tool parallel turns run in `0.51–0.54` s.
- **Why we killed a TensorFold RTX PRO 6000 sidecar:** Sweeping `TF_DS_HOST_EXPERTS_PER_LAYER` at C16 (`60` →
  `1,041.55`, `70` → `1,039.25`, `90` → `986.57`, `110` → `790.73` tok/s) and logging `TF_DS_HOT_SWAP_STATS` showed
  Grace fetches are already `0.8–1.5%` (layer 39: `186 / 23,937 = 0.78%`). TensorFold C16 at `host_e=60–70` is
  single-GPU HBM3e/compute-bound, not Grace-C2C-bound.
- **Split-memory prefill kernel upgrade (`feat/dsv41-1214-prefill-evict`):** Adding `sm_103a` hardware scaled FP4
  conversion (`cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0`), V15 uniform Grace/HBM CTA interleaving, and `RT=4` (`64`-row)
  tiles improved `22,987`-token prefill by `+5.9%` (`3.7689` s → `3.5575` s) and `11,427`-token prefill by `+2.3%`
  (`1.8759` s → `1.8344` s), with bit-exact output (`sha=e300eb9edee3df79`).

### 2. Vision / multimodal status on `1214`

- **TensorFold `TF_DS_VISION=1`:** Extracting `gate_bias_vl.safetensors` (`65` KB, 40 layers from `1214`) and
  `torch_fmha_sm120.cubin` (`617` KB, Blackwell `sm_100` FMHA) let TensorFold boot with the vision tower resident
  (`60` s, `246.6` GiB VRAM, `host_e=74`) at `<0.6%` text penalty (`363.49` code / `382.30` math / `1,033.4` C16).
  However, TensorFold's `dsv41` server wiring is incomplete (`dsv41/lanes.zig:780` still refuses `s.images.len > 0`
  with `HTTP 400`), so HTTP image inputs are not yet served by TensorFold.
- **vLLM M3 (`1214`):** Passed end-to-end multimodal PNG verification on both `U300` (`'Red'` in `0.226` s, `202`
  prompt tokens) and `mix-v1` (`'Red'` in `0.232` s). Use vLLM M3 for `1214` vision and `tool_result` image testing.

### 3. vLLM M3 `U300` vs `mix-v1` same-day A/B on `1214`

Using `stage0/rowmap-s0-u300.json` (`300` hot / `84` cold on layers `0–20`; `285` hot / `99` cold on layers `21–39`)
with a heterogeneous-layer `peer_server2_u300.py` sidecar (`94` s boot, `560` graphs, `68.4` GiB RTX VRAM) against
`rowmap-mix-v1.json` (`285` hot / `99` cold all 40 layers, `73.4` GiB RTX VRAM):

<!-- results -->
| vLLM M3 (`1` GB300 + `1` RTX PRO 6000) | `mix-v1` (`12.44` GiB KV / `2.67M` tok) | `U300` (`6.03` GiB KV / `1.29M` tok) | Delta | Receipt |
|---|---|---|---|---|
| `22K` cold prefill (`max_tokens=1`, med of 3) | 0.4147 s (`53,967` tok/s) | 0.4134 s (`53,580` tok/s) | flat | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| `88.6K` cold prefill (`max_tokens=1`, med of 3) | 1.7292 s (`51,804` tok/s) | **1.6389 s (`54,089` tok/s)** | **+4.4%** | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| C1 Code / Chat / Math, tok/s | 296.95 / 257.90 / 363.10 | **343.98 / 297.84 / 365.79** | +0.7–15.8%* | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C16 aggregate (med), tok/s | **1,884.76** (122.76) | 900.48 (58.38) | -52.2% (regression) | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Batch C32 aggregate (med), tok/s | 2,725.54 (89.74) | **2,833.69** (93.38) | **+4.0%** | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
| Vision PNG (`64×64` red) | `'Red'` in `0.232` s | `'Red'` in `0.226` s | both pass | [log](../../logs/dsv41-flash-1214-one-station/one-station-speedups-2026-12-14.log) |
<!-- /results -->

*\*vLLM M3 remains non-deterministic at `T=0` (distinct hashes across arms). Because `U300` halves the KV pool and regressed C16, keep `rowmap-mix-v1.json` as the default M3 map unless pure 64K+ prefill or C32 dominates.*

## What this does not show

- **No scored quality benchmark yet.** This evaluation checked functional tool calling, multi-turn synthesis,
  end-to-end multimodal PNG classification on vLLM M3, math (`7^100 mod 13 = 9` with thinking off and on), and `D1`
  vs `D0` greedy hash parity. It did not run GSM8K, MMLU-Pro, or a long-context needle sweep on `1214`.
- **Two-Station runs (`TP=2` and `DP2`) pending.** `station-right` GB300 was occupied during this window.

## Hardware and launch

Hardware: one NVIDIA DGX Station GB300 (`256,703 MiB` HBM3e, `power.limit` `1,300` W; `72`-core Grace with `494 GiB`
LPDDR5X) and its PCIe RTX PRO 6000 Blackwell Max-Q (`97,887 MiB`, `power.limit` `300` W). Driver `595.99.02`, CUDA
`13.2`, kernel `7.0.0-1019-nvidia-64k`, Ubuntu `24.04.4` LTS.

### 1. TensorFold Fleet v3.6.1 (`1` GB300)

Pre-build the `sm_103` AOT kit (`361` Triton cubins + `4` EXL3 cubins + `4` RoPE `.f32` tables + `engram.json` +
`dsv41_token_map.json`) and one-time `TP=1` rank cache (`286 GiB`, `96,374` entries) from
[RonanLabsAI/TensorFold](https://github.com/RonanLabsAI/TensorFold) (`ronanlabs/gb300-fleet-v3` @`ccb62ef3a463`), then
serve directly on the GB300:

```bash
CUDA_VISIBLE_DEVICES=<GB300_UUID> TF_DS_VISION=0 \
  tensorfold-native serve /models/hf/deepseek-ai__DeepSeek-V4.1-Flash-1214 \
    --host 127.0.0.1 --port 8010 \
    --parallel 16 --context 65536 --temperature 0 \
    --cache-dir /models/dsv41-1214/rank-cache \
    --cubin-dir /models/dsv41-1214/cubins
```

Add `--no-drafts` to reproduce the `D0` parity run.

### 2. vLLM MegaMoE Grace-only (`1` GB300) and M3 Sidecar (`1` GB300 + `1` RTX PRO 6000)

Uses the exact launcher, `nightly-af7f9488` image (`vllm/vllm-openai@sha256:3af6a45b...`), `mega_peer_hook.py`,
`rowmap-mix-v1.json`, `overlay-58132`, and public `b12x` master `2cc7f66a` documented in
[`recipes/dsv41-flash-sidecar/`](../dsv41-flash-sidecar/), pointed at the `1214` weights:

```bash
# Grace-only (1x GB300, RTX PRO 6000 idle):
MODEL=/models/hf/deepseek-ai__DeepSeek-V4.1-Flash-1214 \
  MEGA_PEER=0 MEGA_COLD_TRT=1 SEQS=32 \
  ../dsv41-flash-sidecar/launch/launch-dsv41-sidecar.sh server

# M3 Sidecar (1x GB300 + 1x RTX PRO 6000):
MODEL=/models/hf/deepseek-ai__DeepSeek-V4.1-Flash-1214 \
  ../dsv41-flash-sidecar/launch/launch-dsv41-sidecar.sh sidecar
MODEL=/models/hf/deepseek-ai__DeepSeek-V4.1-Flash-1214 \
  MEGA_PEER=2 MEGA_COLD_TRT=0 SEQS=32 \
  ../dsv41-flash-sidecar/launch/launch-dsv41-sidecar.sh server
```

## Credits

- **DeepSeek** for `DeepSeek-V4.1-Flash-1214` (MIT).
- **Ash Hart** for [TensorFold](https://github.com/ashhart/TensorFold); our `sm_103a` GB300 port lives in
  [RonanLabsAI/TensorFold](https://github.com/RonanLabsAI/TensorFold).
- **original-el8 (Jason Cook)** for [dgx-station-gb300-research](https://github.com/original-el8/dgx-station-gb300-research)
  (Apache-2.0): the M3 sidecar, `mega_peer_hook.py`, and `rowmap-mix-v1.json`.
- **b12x / Local Inference Lab** for [b12x](https://github.com/local-inference-lab/b12x) (Apache-2.0).
