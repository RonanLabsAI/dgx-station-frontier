# One DGX Station is enough for Ling-3.3-flash

Use **gb5** for a single user with a mix of tasks, or **gb3** for eight simultaneous streams. Both run the full [Xylolabs NVFP4 checkpoint](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4) on one GB300 with Grace memory. The extra RTX PRO 6000 improved some workloads. Neither RTX configuration beat gb5 on the eight held-out requests.

## What we measured

December 26, 2026 PT. All rates are tokens per second. Prose, code and math measure generation after the first token. C4 and C8 measure aggregate output including prompt time. Prefill measures input at roughly 32,500 tokens. Mixed counts all 4,096 output tokens divided by the total request time, including prompts. Dashes mean unmeasured.

<!-- results -->
| Profile | Prose | Code | Math | C4 | C8 | Prefill | Mixed | First pass out of sixteen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Original](../../logs/ling33-one-station/benchmark.log) | 76.44 | 105.41 | 129.28 | 137.16 | — | 4008.7 | — | 14 |
| [Uniform cache](../../logs/ling33-one-station/benchmark.log) | 134.44 | 190.37 | 202.66 | 277.68 | 96.41 | 3495.8 | — | 14 |
| [GB300 `gb3`](../../logs/ling33-one-station/benchmark.log) | 133.43 | 163.91 | 189.05 | 286.78 | 305.18 | 6526.3 | — | 15 |
| [GB300 `gb4`](../../logs/ling33-one-station/benchmark.log) | 132.72 | 189.54 | 215.96 | 279.75 | 266.41 | 6518.7 | 166.12 | 14 |
| [GB300 `gb5`](../../logs/ling33-one-station/benchmark.log) | 128.09 | 192.98 | 211.65 | 277.61 | 264.88 | 8657.3 | 171.85 | 15 |
| [RTX `160`](../../logs/ling33-one-station/benchmark.log) | 122.68 | 193.04 | 199.1 | 272.86 | 262.39 | 6595.5 | 170.81 | 15 |
| [RTX `96`](../../logs/ling33-one-station/benchmark.log) | 128.56 | 197.61 | 217.0 | 288.12 | 284.86 | 6559.9 | 166.42 | 15 |
<!-- /results -->

[Individual timings, retrieval checks and RTX counters](runs.json) · [Benchmark summary](../../logs/ling33-one-station/benchmark.log) · [Earlier two-Station setup](../ling33-flash-dgx-stations/)

The original single-Station setup used direct UVA reads for 112.5 GiB of expert weights, a 4,096-token batch budget and a 40,960-token limit. The tuned profiles back 253.125 GiB of weights and scales with Grace memory. A CUDA cache holds frequently used experts in GB300 memory. It loads each missing expert once per step and protects every expert needed by that step. The 60 SiLU layers use SM103 FP4. The eight clamped layers stay on Marlin. We kept the checkpoint intact.

The first uniform cache struggled at eight streams. The recommended layouts use 288 slots per layer plus 64 more on layers 4–13, for 17,920 slots. They schedule 16,384 tokens with a 65,536-token limit. The four- and five-token DSpark profiles split calls of 33–64 rows. The five-token profile also caches short prefills up to 160 rows. Larger prefills read directly from Grace. Several settings changed together.

## Run one profile

Use a trusted, idle DGX Station with Docker, NVIDIA CDI, Python 3.11 or later and a writable checkout. Keep the sibling two-Station recipe in place for the four shared overlays. The host uses port 18137 on loopback, host IPC, pinned memory and nearly all available GB300 memory. Review the model code before enabling the included `--trust-remote-code` launch.

1. Stage the Xylolabs checkpoint at `/models/hf/Xylolabs__Ling-3.3-flash-NVFP4` and the [Ling DSpark draft](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/5f452e1905d30e78829b2fb0b3bdd9ad461c80db) at `/models/hf/Ling-3.3-flash-dspark-vllm`. Preflight checks both index hashes. The local draft directory name is an alias. The launcher mounts the matching dspark-k configuration over the downloaded config.
2. Supply the local ARM64 image `ling33-vllm:dev872` from [vLLM PR 77379](https://github.com/vllm-project/vllm/pull/77379), revision `999a4e760`, with Python 3.14, SM103 nvcc, FlashInfer and b12x for the RTX path. We do not distribute the image or weights. [Preflight](preflight.sh) pins the tested Docker image ID. For an independently reviewed rebuild, tag it locally with the same name and explicitly set `LING_IMAGE_ID` to its full `sha256:…` ID. Record the change as a different environment. The code checks also need the local `python:3.12-slim` image for isolated execution of generated Python.
3. From this directory run one command. Startup compiles the kernels and waits for the service. Use a fresh working directory per experiment to preserve previous outputs.

| Command | Use |
|---|---|
| `bash start.sh gb5` | Mixed single-user tasks, five draft tokens |
| `bash start.sh gb3` | Eight concurrent requests, three draft tokens |
| `bash start.sh gb4` | Four-token control for the RTX comparison |
| `bash start.sh pair` | Four draft tokens and 96 eligible RTX experts per layer |
| `WIDTH=160 bash start.sh pair` | Four draft tokens and all resident RTX experts eligible |

```bash
profile=gb5  # change to the running profile
curl -fsS http://127.0.0.1:18137/v1/models
bash measure.sh "$profile"
(cd "$profile" && python3 ../long.py && python3 ../holdout.py &&
  for key in 638666 116964 610790; do python3 ../repeat.py "$key"; done)
python3 compare.py "$profile"
docker ps --no-trunc
```

Stop with `bash stop.sh gb5 FULL_MAIN_ID` (substitute the profile and exact ID), or `bash stop.sh pair FULL_MAIN_ID FULL_SIDECAR_ID`. If startup fails before both containers exist, inspect the logs and IDs of the remaining `ling33-local-*` containers before manual cleanup. Do not reuse a stale shared buffer.

## What the RTX did

The optional worker in the same chassis stores 160 experts per layer, ranked by misses on [twelve calibration prompts](calibrate.py). The supplied [map](warm.json) fixes all 9,600 rows. Shared memory carries routed work while the GB300 handles the remaining experts. The b12x worker uses the same weights with explicit activation multipliers of 128. Arithmetic and reduction order can differ.

For the width sweep run `(cd pair && python3 ../series.py --widths 160,96,48,128,0)` on an idle server, then restore with `bash set-width.sh pair 96`. We chose 96 by elapsed time for six fixed 192-token streams. Zero leaves dispatch overhead in place. The independent control is gb4. Run `python3 counters.py` before and after each workload and require increasing rows, matching published and completed counts and zero timeouts. A timeout can lose an expert contribution. Discard that run. The first fixed-width 160 run retained its startup width after a control-thread error. We fixed that thread and restarted for the sweep and 96 run.

## Limits

One measured boot per profile. The original, uniform, gb3 and RTX runs used one Station. The gb4 and gb5 runs used another with the same GPU model. Host and run variance can outweigh small differences. Single-stream medians use three 256-token generations per domain at temperature zero. Batch rates use two repetitions and prefill uses three. Speed probes use unique prefixes. The eight held-out requests each generated 512 tokens and were excluded from calibration and width selection.

All profiles retrieved a key at 34,567 tokens. At 62,816 tokens gb5 got three fixed keys right and gb4 and RTX 96 each got two. Repeated prefixes can be cached. Every profile missed the same first-pass math question. Thinking retries are separate. These small checks cannot establish equivalent accuracy or reliable retrieval across the entire context window.

Run `bash checks.sh` with uv for local checks. [inject.py](inject.py) documents the changes to vLLM's modular expert implementation in [trt.py](trt.py).
