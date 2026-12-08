# GLM-5.3 (full, NVFP4) on one DGX Station: GB300 + Grace + RTX PRO 6000

Full GLM-5.3 (753B parameters, about 40B active, the `RadixArk/GLM-5.3-NVFP4` checkpoint) served from **one** DGX
Station GB300, with knowledge and reasoning quality not worse than the same checkpoint across two Stations. Adding the
Station's RTX PRO 6000 as a warm-expert tier makes it 22% faster for one user.

This is the recipe from a preregistered study ([protocol, amendments and outcome](https://github.com/RonanLabsAI/preregistrations/tree/main/studies/fitdown-glm53-one-station)).
`tools/setup.sh` checks three things against the study's freeze manifest: the 13 route B files listed in
`rb/SHA256SUMS` (the 9 hooks in `rb/patches/`, the 2 sidecar files, the warm set and the tactics); the 9 J-M Recipes
files the baseline mounts, fetched at the same commit (`tools/jm-recipe.sha256`); and the 7,360-slot map it copies
into `rb/configs/`. Not byte-identical: the two launchers, rewritten for portable paths with the serve
arguments and container environment unchanged; and b12x, which the sidecar imports but does not run on this path
(the counted runs mounted b12x `2cc7f66a` with a determinism patch for its own kernels; `setup.sh` fetches it
unpatched).

Two setups, both on one Station:

- **Baseline (BL), GB300 only.** J-M Recipes' slot-cache recipe: all 19,200 routed experts pinned in Grace memory
  and read by the GB300 over NVLink-C2C (vLLM UVA offload), a per-layer HBM cache of 7,360 hot-expert slots, GLM-5.3's
  own MTP layer drafting 2 tokens. Nothing of ours but the launcher.
- **Route B (RB), GB300 + RTX PRO 6000.** The baseline plus a warm tier: the RTX PRO 6000 holds 3,760 experts across
  67 layers (85 GB) and computes them in parallel with the GB300, which skips them. The warm set comes from the
  slot cache's miss histogram on 40 calibration prompts. The 6000 runs FlashInfer's CUTLASS NVFP4 fused MoE with
  pinned tactics, so the weights are the same NVFP4 tensors everywhere. In the study's determinism slice, outputs
  were bit-identical on every item that stayed below 2,048 tokens of context.

## Results

Greedy decoding, three counted replicas per setup, each from a fresh server start. K is GSM8K-500 (thinking off) plus
MMLU-Pro-500 (thinking on, `Reasoning Effort: Max`), 1,000 items. The reference is the same checkpoint on two
Stations (SGLang, TP2 + EP2, all experts in HBM). Speed is the preregistered metric: MTP 2, 16 held-out prompts of
512 tokens, one user, mean of three boots.

<!-- results -->
| Setup | K, % correct | MMLU-Pro, % correct | K vs reference, pts | MMLU-Pro vs reference, pts | One user, tok/s | Receipt |
|---|---|---|---|---|---|---|
| Reference, two Stations | 86.07 | 75.27 | | | | [verdicts](../../logs/glm53-one-station-fitdown/verdicts.json) |
| Baseline, GB300 only | 86.53 | 76.47 | +0.47 | +1.20 | 54.98 | [verdicts](../../logs/glm53-one-station-fitdown/verdicts.json), [speed](../../logs/glm53-one-station-fitdown/speed.json) |
| **Route B, GB300 + RTX PRO 6000** | **87.17** | **77.53** | **+1.10** | **+2.27** | **67.07** | [verdicts](../../logs/glm53-one-station-fitdown/verdicts.json), [speed](../../logs/glm53-one-station-fitdown/speed.json) |
<!-- /results -->

<!-- results -->
| Speed boot | First boot, tok/s | Second boot, tok/s | Third boot, tok/s | Receipt |
|---|---|---|---|---|
| Baseline | 54.87 | 54.92 | 55.14 | [speed](../../logs/glm53-one-station-fitdown/speed.json) |
| Route B | 67.08 | 67.04 | 67.08 | [speed](../../logs/glm53-one-station-fitdown/speed.json) |
<!-- /results -->

Reading the numbers:

- **Both setups passed** the preregistered non-inferiority tests against the reference (margins of 2 points on K and
  3 on MMLU-Pro; both tests must pass). The small positive differences are not a claim that one Station is better:
  their 95% intervals include zero.
- **Route B's slowest boot beat the baseline's fastest**, the preregistered speed test.
- **Per-item correctness moves more than the scores suggest.** An item's correct/wrong label flips between a
  one-Station setup and the reference about twice as often as between two reference boots (see the outcome record).
  Scores match; which items are right moves. The two setups differ from the reference in engine, parallelism, MTP, KV
  dtype and batch size, so this is not attributed to any one of them.
- **Long context was not bit-repeatable.** In the determinism slice the 3 items that passed 2,048 tokens of context
  diverged just after it, on both setups, run to run. That is consistent with GLM-5.3's sparse attention selecting
  its top 2,048 keys non-repeatably; the study compared outputs and did not measure the selected keys.
- **Not tested:** coding quality, multi-user serving (the server holds one sequence; the harness's 16-request cell
  queues behind it), and energy. Prefill was the same on both setups.

## Run it

You need one DGX Station GB300 with its RTX PRO 6000, at least 430 GiB of free Grace memory, Docker with the NVIDIA
CDI devices, and the `RadixArk/GLM-5.3-NVFP4` checkpoint at revision `6e389189` (47 safetensors shards).

```bash
bash tools/setup.sh                       # J-M Recipes @185c8f5, b12x @2cc7f66a; checks every sha256
export MODEL=/path/to/RadixArk__GLM-5.3-NVFP4

# Route B: start the 6000 sidecar first (about 1 minute), then the GB300 server
bash launch/launch-sidecar.sh
R=$PWD/rb WARM=rowmap-c4000.json bash launch/launch-gb300.sh

# Baseline instead (GB300 only)
bash launch/launch-gb300.sh
```

The server listens on port 8031 as `glm-5.3` (OpenAI API), 256K context, one sequence at a time. Loading takes about
7 minutes for the baseline and 14 for route B.

To build a warm set for your own traffic:

```bash
# Run as a script (bash calib.sh), not pasted into an interactive shell: set -e stops it on any failure.
set -e
docker rm -f glm53-gb300 2>/dev/null || true                     # stop any GB300 server from this recipe first
mkdir -p logs; C=$(mktemp -d "$PWD/logs/calib-XXXX")                            # a fresh directory each time
R=$PWD/rb LOGDIR=$C bash launch/launch-gb300.sh                  # route B hooks, no WARM: GB300 only, counting misses
timeout 1800 sh -c 'until curl -sf localhost:8031/v1/models >/dev/null; do sleep 10; done'
python3 calib/run_calib.py 8031 calib/prompts.jsonl              # or your own prompts in the same format
touch $C/capture/DUMP_HIST                                       # the hook checks every 20 s
timeout 120 sh -c 'until grep -q "HIST dumped" "$1"; do sleep 5; done' _ "$C/server.log"   # writes miss-hist-0.json
python3 tools/build_warmset.py $C/capture/miss-hist-0.json --capacity 4000 --out rb/rowmap-mine.json
```

`--capacity 4000` gave our 3,760-expert set after per-layer rounding; it is sized to the 6000's memory.

## Files

| Path | What it is | Source |
|---|---|---|
| `launch/launch-gb300.sh` | GB300 server, baseline or route B | Ours; the J-M recipe's serve flags, unchanged |
| `launch/launch-sidecar.sh` | RTX PRO 6000 warm-expert sidecar | Ours |
| `rb/patches/` | vLLM hooks mounted into the GB300 container for route B | J-M Recipes (MIT) files, some modified; `warm_tier.py` and `geometry.py` ours; `peer_tier_v4.py` derived from original-el8 (Apache-2.0) |
| `rb/sidecar/` | The sidecar server and its FlashInfer kernel wrapper | `peer_server_glm.py` derived from original-el8 (Apache-2.0); `fi_cutlass.py` ours |
| `rb/rowmap-c4000.json`, `rb/fi-tactics.json` | The warm set and the pinned FlashInfer tactics | Ours |
| `rb/SHA256SUMS`, `tools/jm-recipe.sha256` | Freeze-manifest hashes of every file above and of the J-M files the baseline mounts | |
| `tools/build_warmset.py`, `calib/` | Warm-set builder and the 40 calibration prompts | Ours |

Each derived file carries a header naming its source. The slot-cache design, the UVA Grace layout and the 7,360-slot
map are J-M Recipes'. The peer-device expert tier follows Jason Cook's (original-el8) sidecar design. The 6000's
kernel is FlashInfer's.
