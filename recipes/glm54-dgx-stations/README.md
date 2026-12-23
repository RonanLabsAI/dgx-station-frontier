# GLM-5.4 (754B NVFP4) across one and two DGX Stations

We ran Z.ai's **GLM-5.4** (`RadixArk/GLM-5.4-NVFP4`, 435 GiB) with `Inferact/GLM-5.4-DFlash2` (3.6 GiB) across three NVIDIA DGX Station hardware tiers over 35 optimization iterations: one GB300 alone, one complete DGX Station (GB300 + RTX PRO 6000), and two DGX Stations over dual-rail 400G RoCE.

GLM-5.4 has 78 physical layers, and its middle 28 MoE layers (layers 26–53) run twice per token — 106 effective layers in total.

![GLM-5.4 single-user prose decode speed across 1x GB300, 1x GB300 plus RTX PRO 6000, and 2x Stations, with 12-task quality wall clock and prefill/batch ceilings.](glm54-stations-hero.png)

## Measured results

<!-- results -->
| Hardware tier & setup | Prose (`3-rep` med) | Prose (peak) | Code / Math (med) | `32K` prefill | Peak batch | Quality (`12` tasks) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| `1x GB300` stock vLLM UVA | 16.38 tok/s | — | 16.35 / 16.37 | — | 33.0 tok/s | — | [t1-stock](../../logs/glm54-dgx-stations/benchmark.log) |
| `1x GB300` uniform slot cache | — | — | — | — | — | 90.27 s (12/12) | [t1-uniform](../../logs/glm54-dgx-stations/benchmark.log) |
| `1x GB300` tuned (`9,280` emp. slots + `fuse4` + `DFlash-2 k=2`) | 59.01 tok/s | 66.02 tok/s | 56.11 / 58.95 | 2,138.2 tok/s | 84.8 tok/s | 52.74 s (12/12) | [t1-tuned](../../logs/glm54-dgx-stations/benchmark.log) |
| `1x GB300 + RTX PRO 6000` (`native28` + `b12x` + `DFlash-2 k=5`) | 80.03 tok/s | 89.31 tok/s | 79.51 / 75.39 | 3,846.4 tok/s | 124.3 tok/s | 32.78 s (12/12) | [t2-tuned](../../logs/glm54-dgx-stations/benchmark.log) |
| `2x Stations` stock SGLang `1-rail` NCCL | 65.75 tok/s | — | — | — | 451.1 tok/s | — | [t3-stock](../../logs/glm54-dgx-stations/benchmark.log) |
| `2x Stations` tuned (`400G` One-Shot RoCE + PDL + FA4 `DFlash-2`) | 191.29 tok/s | 201.33 tok/s | 177.96 / 165.82 | 10,814.2 tok/s | 1,461.0 tok/s | 15.43 s (12/12) | [t3-tuned](../../logs/glm54-dgx-stations/benchmark.log) |
| `2x (GB300 + RTX PRO 6000)` negative check (`24e` sidecar) | — | 120.88 tok/s | — | — | 1,270.5 tok/s | — | [t3-4gpu-neg](../../logs/glm54-dgx-stations/benchmark.log) |
<!-- /results -->

On `2x Stations`, single-boot code decode reached **212.64 tok/s** and 2-rep median C32 batch reached **1,391.4 tok/s** ([log](../../logs/glm54-dgx-stations/benchmark.log)). All 38 benchmark runs and 17 quality runs are recorded in [`logs/glm54-dgx-stations/benchmark.log`](../../logs/glm54-dgx-stations/benchmark.log).

![Optimization waterfall across one Station and two Stations, including the negative 4-GPU NVFP4 sidecar check.](glm54-iteration-progression.png)

## Key changes

1. **Day-0 vLLM `glm_loop` quantization fix (`kit/patches/sitecustomize.py`):**
   `GlmLoopForConditionalGeneration` creates 106 logical decoder layer indices (`82..105` for coda), whereas `RadixArk/GLM-5.4-NVFP4` keys `modelopt_mixed` `quantized_layers` by physical checkpoint IDs (`3..77`). Coda layers silently fell back to BF16 (+288 GiB OOM). Mounting `sitecustomize.py` at `/usr/lib/python3.14/sitecustomize.py` translates logical prefixes (`82..105 -> 54..77`, `54..81 -> 26..53`) cleanly.
2. **Loop-aware native pinning + `b12x` SM120 warm tier (`kit/patches/slot_cache_hook.py`, `kit/sidecar/peer_server_glm.py`):**
   Pinning all 28 double-executed looped layers (`26..53`) natively in GB300 HBM3e and running 47 outer warm-expert layers on the RTX PRO 6000 with FlashInfer's experimental `b12x` SM120 kernel cut peer wait from `114.4 us` (CUTLASS) to `13.5–15.5 us`, placing `341.8 GiB` (~96% of routed calls) in GPU VRAM.
3. **Bandwidth-optimal speculative length:**
   `DFlash-2 k=2` minimized Grace C2C miss thrashing on `1x GB300`; `k=5` (`k=3` for C8/32K prefill) won once the RTX PRO 6000 absorbed outer misses; full `block_size=8` with FA4 draft attention, One-Shot RoCE Fused Add+RMSNorm (`OS_BLOCKS=16`), PDL, and `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1` won on `2x Stations`.
4. **Honest negative result on `2x (GB300 + RTX PRO 6000)` for NVFP4:**
   Because two GB300s (512 GiB HBM3e) already hold 100% of the 435 GiB NVFP4 checkpoint in HBM3e, offloading 24 experts per layer to the RTX PRO 6000s over PCIe/SHM slowed every batch size.

## Reproduce

### 1× GB300 (`vllm/vllm-openai:glm54`)

```bash
SLOTS=96 SLOTMAP=slotmap-1gpu-emp-9280.json SPEC=dflash2 DFLASH_TOKENS=2 \
  FUSE_COPY=1 COPY_BLOCK=8192 KV_MEM=6442450944 KV_DTYPE=nvfp4_ds_mla \
  ROUTER=torch SCALAR_FUSE=1 SCALES_TO_HOST=1 BYPASS_TOKENS=32 \
  launch/launch_vllm_1station.sh
```

### 1× GB300 + 1× RTX PRO 6000 (`vllm/vllm-openai:glm54` + `b12x`)

```bash
IMAGE=vllm/vllm-openai:glm54 E3_KERNEL=b12x E3_SHM=/dev/shm/routeb_glm54_t2d \
  ROWMAP=$PWD/configs/rowmap-t2-outer47-b12x-92.json \
  launch/launch_sidecar.sh

SLOTS=48 SLOTMAP=slotmap-t2-native28-48all.json NATIVE_LAYERS=26-53 \
  WARM=rowmap-t2-outer47-b12x-92.json E3_SHM=/dev/shm/routeb_glm54_t2d \
  SPEC=dflash2 DFLASH_TOKENS=5 FUSE_COPY=1 COPY_BLOCK=8192 \
  KV_MEM=5368709120 KV_DTYPE=nvfp4_ds_mla ROUTER=torch SCALAR_FUSE=1 \
  SCALES_TO_HOST=1 BYPASS_TOKENS=32 ROUTEB_MAX_T=32 \
  launch/launch_vllm_1station.sh
```

### 2× Stations (`lmsysorg/sglang:glm-5.4`, rank `0` and rank `1`)

```bash
HEAD=<HEAD_IP> DD=1 ONESHOT=1 FUSED=1 PDL=1 OS_BLOCKS=16 NVFP4_PER_TOK=1 \
  SPEC=dflash2 DFLASH_BLOCK=8 DFLASH_TOKENS=8 DFLASH_BLOCK_VERIFY=1 \
  MEM_FRAC=0.92 CG_MAX_BS=32 \
  EXTRA_ARGS="--speculative-dflash-attention-backend fa4 --disable-multimodal --enable-flashindexer" \
  launch/launch_sglang_2station.sh <0|1>
```

### Benchmark & 12-task quality check

```bash
python3 bench.py --base-url http://127.0.0.1:8031/v1 --model glm-5.4 --tag verify --mode full --concs 2,4,8 --out verify.json
python3 quality_check.py --base-url http://127.0.0.1:8031/v1 --model glm-5.4 --tag verify --out verify-quality.json
```
