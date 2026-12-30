# Validation on Apple Silicon

Start in the repository root. Tests use synthetic inputs checked into `examples/` and `tests/fixtures/`. Hardware checks require local checkpoints and `jq`. They fail if the chosen prerequisites are missing. They write reports, model paths, generated tokens and sometimes full checkpoints to private temporary directories under `.build/`. Keep these out of published artifacts. Save any reports you need before `make clean`.

The [M4 Max adversarial audit](adversarial-audit.md) compares Metal gradients and held-out scores with independent PyTorch FP64 calculations. It also covers corpus overlap, synchronized benchmarks, crash recovery and checkpoint integrity.

## Core checks

```sh
make setup
make check
make smoke
make verify-quantize-distill
make doctor
make verify-access
make verify-remote-policy
# With Xcode’s optional Metal component
make verify-metallib
make verify-aot
make audit
```

The generated Metal library currently has **235 kernels**. Check `temper metal info --json` for the count in your executable. Older benchmark receipts identify the binary used for that measurement.

Run `make lint` separately to review diagnostics. With Blood 0.0.25 it exits nonzero on existing warnings in the Metal code and training tests. `make check` does not run the linter.

`make verify-quantize-distill` uses `jq` and the built-in CPU decoder. It compares planned sizes with verified Q4, Q8, FP8 and Int4 exports, checks cache hashes independently with `shasum`, removes access to the teacher and data, then trains and reloads LoRA and dense students. It also exercises tokenizer and manifest rejection, compares online plans and runs one live teacher update.

`make check` verifies that the generated Metal library matches the Blood source, checks types and runs native tests. `make smoke` trains the small decoder, renders the dashboard, exports and reloads a checkpoint and checks that a mismatched reference stops publication. `make doctor` exercises CPU, Metal, MLX and Core ML with a Neural Engine compute-plan check. `make verify-access` uses `curl` and `jq` to run all three loopback services with synthetic data. It checks Host, Origin and fetch metadata, JSON content types, streaming, browser isolation, public model IDs and file permissions under a permissive shell mask. It also resumes a local run through the worker and checks both download paths for portable metadata and identical adapter bytes. The CPU loopback policy test uses isolated client and server directories, a server-selected verifier, warm-start SFT, resumed RLVR and an adapter export.

With Xcode’s optional Metal component, run `make verify-metallib` to build a standalone library, create all example pipelines, compare runtime and offline results and reject mismatched source, metadata and binary bytes. `make verify-aot` compares the source identity and runs strict Metal gradient checks in both the runtime and embedded training executables.

After changing `src/apple/lanes.blood` or the [Metal compiler](../pkg/metal/README.md), run `make kernels` and review the generated source. For releases, `make audit` scans the index and Git history with Gitleaks. `make source` repeats the audit and archives the committed tree under `.build/temper-<revision>.tar.gz` with a SHA-256 checksum.

The [fixture guide](../tests/fixtures/README.md) explains the independent token IDs and prompt masks. The tests compare every ID and mask bit, including reasoning, tool responses, quoted control tokens and the final recipient. `make verify-models` repeats the comparisons with full tokenizers and checks gradients for Qwen3.5, Qwen4, Muse, Inkling and Neutrino. LFM3 has [separate checks](#lfm3) for its mixed operator schedule.

## Real checkpoints

Set the paths to compatible local checkpoints. The command-line model detector uses their metadata. The test targets below require the sizes, precision and family variants shown.

```sh
export QWEN35="$HOME/models/Qwen3.5-0.8B"
export QWEN35_Q4="$HOME/models/Qwen3.5-0.8B-4bit"
export MUSE="$HOME/models/Muse-Glimmer-1.5-30B-MLX-4bit"
export INKLING="$HOME/models/Inkling-2-Mini-MLX-4bit"
export NEUTRINO="$HOME/models/Neutrino-2"
export QWEN4="$HOME/models/Qwen4-35B-A3B-MLX-4bit"
export INFERRAX="$(command -v inferrax)"

make verify-models
make verify-backends
make verify-qwen35-q4
make verify-warm-start
make verify-qwen4
make verify-neutrino
make verify-neutrino-loop
make verify-muse-policy
```

- `verify-backends` trains two Qwen3.5 layers on all four backends. `verify-qwen35-q4` checks all 30 Metal derivatives twice, first from the paired measurement and independently from the direct FP32 training losses. It also checks the pinned Q4 model digest, both prompts, cached greedy token IDs, termination and first-token logit rankings against [full-prefix Transformers results](../tests/fixtures/qwen35-forward.json). Absolute logit errors must be below 0.001 for CPU, Metal and MLX, and 0.25 for Core ML's FP16 tiles. This measures decoder agreement. A model can still produce a wrong answer.
- `verify-qwen4` checks 42 factors each for sparse decoding and grouped expert training.
- `verify-neutrino` tests the native Neutrino-2 checkpoint from Fermion Research, with real SFT, traffic budgets, fusion and Inferrax decoding. `verify-neutrino-loop` exercises 128 adapter factors across eight layers, including the three-pass loop. Review [the model terms](../NOTICE.md) before use.
- `verify-warm-start` and `verify-muse-policy` test seeded rollout groups, the frozen initial KL reference, explicit base control, deterministic external verification and actual policy updates. The Qwen test moves the initial export and checks resumed parameters and optimizer progress against uninterrupted training.

### LFM3

Each target requires only the named local checkpoint. Run either independently. They check the pinned weights before and after the run. The [Transformers references](../tests/fixtures/README.md#lfm3) are recorded, so verification needs no Python, network access or model-supplied code.

```sh
make verify-lfm3 LFM3="$HOME/models/LFM3-1.7B"
make verify-lfm3-q4 LFM3_Q4="$HOME/models/LFM3-1.7B-OptiQ-4bit"
```

1. Compare every training token, assistant mask bit and generation prefix for eight conversations, with thinking on and off.
2. On CPU and Metal, match three cached greedy sequences, stop behavior and the first-step top ten IDs in order. Each absolute logit difference must be below 0.001. The 296-token case exceeds the sliding window.
3. On Metal, check both factors of all 26 LoRA projections in layers 20–23. The first central difference and the fitted slope must each agree with the analytical norm within 1%. Verify every factor's name and size. The short probe must pass using both direct FP32 losses and the independent paired forward. A second probe uses the 18-token arithmetic prompt and its first greedy token to exercise the Metal attention kernels. Its paired losses must agree with the ordinary decoder at each radius.
4. Compare the first CPU and Metal training losses and gradient norms. Run eight Metal updates on one repeated example. Require final loss below 0.1 and below the initial loss. Reload the exported adapter, fuse it, then require both decoders to produce `ORD` and the stop ID. OptiQ must also preserve the original tensor size, all 13 four-bit and 13 eight-bit projections and the same output with `--dtype source`. This is a memorization check. Use a held-out set to measure generalization.

The receipt directory includes `parity.json`, `gradients.json`, `attention-gradients.json`, `timing.json`, the adapter and the fused checkpoint.

### Parallel policy sampling

The [Metal rollout test](../src/apple/muse_tests.blood) uses a fixed seed and compares seven continuations at batch widths 1, 2, 3 and 4. It checks every generated token and the final random generator state. Some continuations stop on the first token. The last batch can be shorter than the others. The [sampling tests](../src/apple/sampling_tests.blood) also compare bounded sampling with the full vocabulary and exercise prompt lengths on either side of the 512-token chunk boundary.

On real weights, `make verify-muse-policy` trains a 16-layer seed adapter, then starts two groups of four answers from those exact weights. Only the KL reference changes. The [policy checks](../tests/muse-policy.jq) require identical token hashes and rewards, zero initial KL for the warm-start reference, positive initial KL for the base reference and distinct updated weights after two policy updates.

### Decoder derivatives

`temper doctor --gradients --model PATH --device metal --num-layers 2 --json` checks both nonzero LoRA factors in each projection. For each matrix the direction is the normalized analytical gradient. The expected directional derivative is its norm. The initial centered-difference radius is `h = min(0.01, 0.002 / norm)`. Before observing the perturbed losses, Temper chooses additional radii for small predicted changes. Below `h × norm = 0.0005 × min(1, loss)` it includes 2h, and below `0.00005 × min(1, loss)` it also includes 3h and 4h. The fit weights the slope for radius jh by j².

Every pair records `h`, both loss values and the ordinary decoder losses. For Qwen3.5 and LFM3 on Metal and CPU a second numerical forward evaluates the two perturbed adapters side by side. A small change in the DeltaNet decay or a scalar LFM3 attention gate can disappear when two large FP32 logits round independently. The paired calculation projects the midpoint and half-difference through the frozen matrix in the same backend batch. It reconstructs both results, applies the actual displaced LoRA factors and evaluates the nonlinear operations and full-vocabulary losses in FP64 on the CPU. The analytical gradient always comes from normal training. Pairing is selected by architecture and backend before observing any measurements.

Each paired loss must agree with the corresponding direct forward within `1e-5 × max(1, loss)`. The JSON includes `max_direct_first_pair_error` so callers can inspect FP32 cancellation separately. The [direct check](../tests/direct-pairs.jq) additionally requires the FP32 first-pair and fitted slopes to pass the same 1% limit on Qwen3.5 Q4 and on both short LFM3 probes. For other model families the direct scores define the numerical differences.

Both the first pair and the fit must be finite, positive and **within 1%** of the analytic norm. [The independent check](../tests/derivatives.jq) recomputes the slopes from the recorded losses and checks the chosen radii before reconstructing the error. Across two layers the five-model gate checks 30 Qwen3.5, 32 Muse, 32 Inkling, 32 Neutrino and 42 Qwen4 factors. Unit tests also perturb individual coefficients and compare CPU and GPU adjoints.

### M4 Max end-to-end check

Point `MUSE` at an affine 4-bit Muse-Glimmer 1.5-30B QAD checkpoint and set `INFERRAX` to the executable. Run `make verify-m4`. The test checks the actual chip, gradients and templates, times four SFT updates, verifies decreasing loss, exports an MLX adapter and fuses two layers. It compares the base, live and fused answer logits and checks both raw IDs and full generation in Inferrax. The original shard hashes must remain unchanged. The training sample is repeated to measure optimization and prefix reuse. Use a held-out split for quality comparisons.

To use another Mac without installing Blood, copy [the worker bundle](remote.md), `tests/` and `examples/reasoning.jsonl` into a common directory. Run `make -f tests/verify.mk verify-m4 TEMPER=./temper-macos-arm64/temper` with the same environment variables. Reserve enough disk space for the merged model.

### Sixteen-layer Muse training

With the same M4 Max, Q4 checkpoint and environment, use the public [YAML recipe](../examples/muse-sft.yaml) to reproduce two training checks. Both use a fresh workspace and write a timing report and a redacted metrics SVG. Each run has 32,243,712 trainable parameters in the last 16 decoder layers.

```sh
make verify-muse-yaml
make verify-muse-1536
```

- `verify-muse-yaml` runs the example as written, with the checkpoint directory supplied by `MUSE`. It requires eight optimizer updates over 32 microbatches. It checks every warmup rate, evaluation and checkpoint steps 4 and 8, best adapter promotion, and the loss decrease.
- `verify-muse-1536` extends the same public prompt and reasoning with repeated words. Preflight must find exactly 1,536 tokens and 202 supervised positions. It times one update on one microbatch followed by evaluation. The [checks](../tests/muse-sft.jq) require GPU-resident checkpoints, at most 49 submissions, less than 250 MB of transfers in each direction and no scratch overflow.

The training and evaluation inputs are identical in both tests. These runs measure optimization and Metal traffic. Use a held-out split for quality comparisons. The step timer excludes evaluation, saving and startup. The wall timer covers the full training command.

The metrics below come from an earlier M4 Max run of the eight-update recipe, rendered with Temper’s metrics view. The GPU and transfer counters describe the last update.

![Temper on a 16-layer Muse run with eight optimizer updates, 16 Metal submissions and 197.7 MiB peak scratch memory on the final update](assets/metal.svg)

### Checking a large Q4 export

For any adapter, use `temper fuse RUN --plan` to preview tensor storage. When automatic FP16 promotion would add more than 2 GiB the whole export stays at source precision. Use `--verify-against DIR` with an independent export to require byte equality of every text tensor. Auxiliary vision tensors can remain in the original checkpoint layout.

The optional `verify-muse-fusion` integration gate targets the 16-layer, rank-16, scale-16 QAD variant with 128 dense projections and group size 128. It checks automatic and source precision, explicit FP16 planning, byte equality of all 1,463 text tensors and agreement between Temper and Inferrax. It requires an independently frozen case with a three-step reasoning response and final answer.

```sh
export MUSE_ADAPTER="/path/to/adapter"
export MUSE_REFERENCE="/path/to/independent-mlx-lm-export"
export MUSE_CASE="/path/to/local-case.json"
make verify-muse-fusion
```

Use one JSON object with `messages` (the prompt only), `prompt_tokens`, `completion_tokens`, `prompt_ids_sha256`, `completion_ids_sha256` and `answer` (the exact visible text). Derive the two ID lists with the reference tokenizer and decoder, with high effort, date 2026-02-28 and at most 128 generated tokens. Include the final end-of-turn ID in the completion. For each list hash the compact JSON array of integers without a trailing newline. The test checks both pinned hashes, the reasoning and answer boundaries, and source and adapter checksums. The case stays local. Reports omit its messages and answer.

## Measuring performance

Use `temper doctor --metal-profile --model PATH --projection gate --lengths 512,1024,1535,1536 --repeats 3 --json` for a tiled Q4 comparison. It checks every output and input adjoint before timing the GPU. For training inspect `temper runs metrics RUN --json`. Compare the same input IDs, supervised spans, accumulation, caching, adapter settings and device. `metal_upload` and `metal_readback` count explicit copies, `metal_mapped` counts mapped spans, and `metal_gpu_ms` measures GPU work. Memory mapping and paging still affect wall time.
