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

## What this does not show

- **No scored quality benchmark yet.** This day-zero evaluation checked functional tool calling, multi-turn synthesis,
  math (`7^100 mod 13 = 9` with thinking off and on), and `D1` vs `D0` greedy hash parity. It did not run GSM8K,
  MMLU-Pro, or a long-context needle sweep on `1214`.
- **Short completions and single-shot C1.** Every run here used `256` output tokens and a `1.7K`-token prefill prompt
  (not the `8,192`-in / `1,024`-out random-id shape used in [`recipes/dsv41-flash-sidecar/`](../dsv41-flash-sidecar/)).
  DSpark acceptance varies run-to-run on single-shot C1, so treat single-stream gaps under `5%` as within noise.
- **Vision / CUA untested.** TensorFold ran with `TF_DS_VISION=0` (text-only), and none of the runs exercised `1214`'s
  updated multimodal `tool_result` template path.
- **No C32 on TensorFold.** TensorFold was configured with `--parallel 16`, so its batch curve stops at C16.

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
