# Muse Glimmer on the GB300 with TensorFold

We ran Muse Glimmer 1.5 30B on one NVIDIA DGX Station GB300, one request at a time.
The biggest saving came from pairing INT4 Glimmer with its matching INT4 DFlash-2 assistant.
The assistant predicts several tokens ahead. Glimmer checks them together.

![Time to complete the same tasks fell from 83.03 seconds with BF16 to 12.25 seconds after tuning. All five configurations passed all 26 tasks.](muse-glimmer-gb300.png)

## What changed

<!-- results -->
| Configuration | Sum of request times | Functional checks | Evidence |
|---|---:|---:|---|
| `BF16` | 83.034 s | 26/26 | [baseline](../../logs/muse-glimmer-gb300/benchmark.log) |
| `INT4` | 68.248 s | 26/26 | [quantized](../../logs/muse-glimmer-gb300/benchmark.log) |
| `INT4 + INT4 DFlash-2` | 18.244 s | 26/26 | [speculative](../../logs/muse-glimmer-gb300/benchmark.log) |
| Add prompt caching | 17.143 s | 26/26 | [cached](../../logs/muse-glimmer-gb300/benchmark.log) |
| Add CUDA and planner changes | 12.252 s | 26/26 | [tuned](../../logs/muse-glimmer-gb300/benchmark.log) |
<!-- /results -->

The [log](../../logs/muse-glimmer-gb300/benchmark.log) includes each request's elapsed time,
input reuse, output length and request hash. These are individual passes with the same prompts.
The model name in the request changes between builds. The last two runs used an 8 GiB prompt
cache. The final server allowed 12,288 context tokens instead of 8,192. Answers varied in
length. These timings include generation and exclude model load. We used these short tasks
to tune the recipe, so the scores say little about unfamiliar repositories.

Separately, the tuned build delivered **223.5 tok/s** on a prose prompt and **343.5 tok/s**
when asked to write a CSV parser. We timed five serial requests after warmup per start,
pooling output tokens over client wall time across two starts for prose and three for code.
Each request reused 8,190 of 8,192 input tokens and forced 1,024 output tokens.
The fixed prompts measure speed only.

## Build and run

Use Linux aarch64, CUDA 13.2, Zig 0.17.0, Python 3 and the Hugging Face CLI with access
to the checkpoints. Run from this directory. The [patch](glimmer.patch) combines attention
staging, DFlash-2 tree tuning, packed FP32 conversion of INT4 weights, matrix loads and
double-buffered activation copies in the vocabulary projection. The measured tuning build
used replacement CUDA modules. The commands below build the equivalent sources from scratch.

```bash
set -eu
git clone https://github.com/ashhart/TensorFold.git src
git -C src checkout --detach 0df3436105adacaba792b642520102afd69dd520
git -C src apply "$PWD/glimmer.patch"
(cd src && zig build native -Dsm=103 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast -j20)
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf --local-dir int4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir drafter
```

Set `CUDA_VISIBLE_DEVICES` to the reserved GB300 and export a fresh private
`TENSORFOLD_API_KEY` in the server and client shells. Use a fresh private server for
each measurement. Keep the loopback endpoint private. The prompt cache is for trusted inputs.

```bash
export GLIMMER_TREE_SCALE=0.6 GLIMMER_TREE_FLOOR=0.01
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
: "${CUDA_VISIBLE_DEVICES:?select one GB300}" "${TENSORFOLD_API_KEY:?set a private key}"
src/zig-out/native/bin/tensorfold-native serve "$PWD/int4" \
  --drafter "$PWD/drafter" --backend cuda --device 0 --host 127.0.0.1 --port 18777 \
  --name dflash --context 12288 --parallel 1 --prompt-cache-gib 8 \
  --require-api-key --no-pull --no-update-check
```

In the client shell, run the original tasks at temperature zero, low reasoning effort
and a 2,048-token limit per request.

```bash
python3 compare.py dflash run.jsonl --port 18777
python3 - <<'PY'
import json
rows = [json.loads(line) for line in open("run.jsonl")]
assert len(rows) == 26 and all(r["finish"] == "stop" and r["answer"] for r in rows)
print("Summed request time in seconds", round(sum(r["seconds"] for r in rows), 3))
PY
```

Completion alone does not establish correctness. Inspect both generated functions and
test them with [checks.py](checks.py) in a disposable, isolated environment. For the
22 review prompts require a correct verdict and a valid counterexample for each bug.
For the two untrusted-input tasks check that only the permitted data is returned.
The requests are defined in [pilot.py](pilot.py) and [history.py](history.py).

For the first four rows build the same revision without the patch and set context
to 8,192. Start with cache zero. For plain INT4 and BF16 replace the drafter option
with `--no-drafts`, select the corresponding checkpoint and use `int4` or `bf16` as
both server and client model name. The BF16 checkpoint is
`meta-models/Muse-Glimmer-1.5-30B` revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`.
Use different output files for each run. Avoid increasing the tree cutoff experimentally
on this revision. Short draft chains can trigger an invalid hold count.

Built on [Ash Hart's TensorFold](https://github.com/ashhart/TensorFold/tree/0df3436105adacaba792b642520102afd69dd520).
See the [notices](../../NOTICE). Model weights are downloaded separately.
