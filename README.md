# Temper

An independent [Blood](https://github.com/anomalyco/blood) implementation of the open-source [Grad](https://github.com/Gradiated/grad) workflow for Apple Silicon. This project has no affiliation with or endorsement from Gradiated.

Train, evaluate and serve text models locally. One Blood executable includes the trainer, terminal dashboard, inference server, local web UI and remote job server. No account, telemetry or paid service is required. Runs live in `.temper/` by default. Set `TEMPER_HOME` to share a workspace across directories.

> **Developer preview.** Use a trusted, single-user Mac. The local servers have no authentication. Blood 0.0.25 is pre-alpha and its TLS stack is unaudited. Read [Security and privacy](SECURITY.md) before handling data or starting a worker.

![A Temper training session with a loss chart, best checkpoint and event log](docs/assets/dashboard.svg)

## Install

Use an Apple Silicon Mac with the Command Line Tools, [mise](https://mise.jdx.dev) and [Homebrew](https://brew.sh). Activate mise in the shell first.

```sh
make setup
make doctor
make check
make install
temper --version
```

The repository pins [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25). Setup installs it with mise, installs `mlx-c` if needed, fetches the locked Blood packages and builds `.build/temper`. The default install location is `~/.local/bin/temper`. Put that directory on `PATH` or use the build output directly. `make bundle` prepares a self-contained folder for [a second Mac](docs/remote.md).

The application and kernel compiler are written in Blood, including tokenization, model math, analytical gradients, optimization, artifact I/O, services and generation of the Metal programs. It calls Metal, MLX C and Core ML through native bindings. Python is optional for user-supplied reward checkers. Model weights are separate and have their own licenses.

For a standalone executable with precompiled training kernels, install Xcode’s optional Metal component and run `make aot`. Inspect `.build/temper-aot metal info` or run `make verify-aot` to compare it with the runtime build. Both executables include the [Blood to Metal compiler](pkg/metal/README.md).

## Run a first job

```sh
temper train -f examples/quickstart.yaml --device cpu --preflight
temper train -f examples/quickstart.yaml --device cpu
temper runs view support-sft
temper eval support-sft --baseline base
temper artifacts export support-sft --format mlx -o ./support-adapter
```

The example uses a small, randomly initialized two-layer decoder so it works offline and exercises the whole training loop. Use a pretrained checkpoint for meaningful generation. In the illustrated run the validation minimum was at step 55 of 90. The exported adapter comes from step 55. The final optimizer checkpoint is still available for resume.

Press `m` for detailed metrics, `l` for logs, `?` for help and `q` to detach. Press `c` and confirm with `y` to request cancellation. Use `temper runs view RUN --svg report.svg` to capture the same grid, or `temper ui RUN` for a local browser view. Add `--redact` to the SVG command to hide names, paths, identifiers and log text.

## Use real weights

```sh
temper models pull qwen3.5 --quantization q4 --plan
temper models pull qwen3.5 --quantization q4 --max-download-gb 1
temper infer qwen3.5 "What is the capital of Italy?" --stream
temper train examples/support.jsonl --name tickets --model qwen3.5 \
  --device metal --rank 8 --lora-scale 2 --num-layers 2 \
  --learning-rate 0.0006 --schedule cosine --warmup-steps 3 --epochs 12 \
  --eval-split 0.25 --eval-every 9 --save-every 36
temper eval tickets --metric exact --baseline base --max-tokens 8
temper infer tickets "My card was charged twice." --max-tokens 8
temper chat tickets
temper fuse tickets -o ./tickets-merged
```

The ticket example learns to emit `orders`, `billing` or `technical`. On an M1 the small 4-bit checkpoint labeled all three held-out rows correctly after 108 steps. This is a pipeline example with a tiny validation set.

A local checkpoint can have any directory name. Use its path as the model, register it once with `temper models add NAME PATH`, or place the canonical directory under `~/models`. Temper also checks the local Hugging Face cache. Only an explicit pull or import fetches model or dataset files.

| Family | Example input | Decoder support |
| --- | --- | --- |
| Qwen3.5 | `Qwen3.5-0.8B` | Dense 0.8B, 2B, 4B, 9B and 27B configurations, hybrid Gated DeltaNet and full attention |
| Muse-Glimmer | `~/models/Muse-Glimmer-1.5-30B-MLX-4bit` | 1.5-30B, global and sliding attention, recipient-aware reasoning |
| Qwen4 | `Qwen4-35B-A3B` | Linear and indexed attention, per-layer embeddings, routed and shared experts |
| Inkling | `Inkling-2-Mini` | Loop decoder, mixed precision and MLX-quantized experts |
| Neutrino | `Neutrino-2` | Native `neutrino-2-mac.weights` checkpoint and tokenizer |

`temper models list` shows the catalog and local availability. `--device auto` picks Metal on macOS. `--device mlx` uses the MLX GPU stream, `--device ane` uses Core ML projections with a verified Neural Engine plan, and `--device cpu` uses the host kernels. The CPU also handles control flow and operations outside the selected accelerator path. Core ML controls final placement. Large models require sufficient unified memory and disk space, particularly for optimizer checkpoints and fused weights.

## Train Muse and use the result

```sh
m="$HOME/models/Muse-Glimmer-1.5-30B-MLX-4bit"
temper datasets tokenize examples/reasoning.jsonl --model "$m" \
  --thinking on --mask-prompt --current-date 2026-02-28 --json
temper train -f examples/muse-sft.yaml --preflight
temper train -f examples/muse-sft.yaml --adapter-path ./muse-adapter
temper infer "$m" "Say hello" --adapter ./muse-adapter --max-tokens 128 --json
temper fuse --model "$m" --adapter-path ./muse-adapter --plan
temper fuse --model "$m" --adapter-path ./muse-adapter --save-path ./muse-merged
```

Check the projection size with `temper fuse --plan` before exporting a large adapter. If FP16 promotion would add more than 2 GiB, the default keeps the source layout. See [the Q4 verification procedure](docs/validation.md#checking-a-large-q4-export) for an independent comparison.

The [16-layer example](examples/muse-sft.yaml) runs eight AdamW updates with four microbatches each, checkpointed LoRA, dropout, warmup, evaluation and automatic promotion. Temper counts `iters`, save and evaluation intervals, and the learning rate horizon in optimizer updates. It deliberately reuses a single example for both splits. For real work provide distinct training and validation files. In MLX-LM, `scale: 20` multiplies `B(A(x))` directly. With rank 16 that is equivalent to `--lora-alpha 320`. Temper applies the division by rank exactly once.

![Metal metrics from the M4 Max 16-layer run](docs/assets/metal.svg)

Reproduce the two dashboard examples with [the validation instructions](docs/validation.md#sixteen-layer-muse-training) and [the quickstart](examples/quickstart.yaml). The quickstart image uses a placeholder run ID and start time.

## Guides

- [Training recipes and checkpoint semantics](docs/training.md) covers SFT, continued pretraining, decisions, DPO, embedding, routing and deterministic-verifier GRPO.
- [Local workflows](docs/usage.md) covers datasets, projects, evaluation, inference, OpenAI-compatible endpoints and export.
- [Remote training](docs/remote.md) shows how to run the same binary behind an SSH tunnel and download an adapter.
- [Blood to Metal](pkg/metal/README.md) documents the standalone compute compiler, checked kernels and reusable GPU bindings.
- [Validation](docs/validation.md) explains the independent tokenization, derivative and hardware checks.
- [Security](SECURITY.md) describes the trust boundaries for the servers, model files, kernels and verifiers.

## Development

```sh
make check         # compare generated Metal, type check and run native tests
make smoke         # isolated train, inspect, infer, fuse and reload
make verify-access # exercise the HTTP listeners and check output permissions
make kernels       # regenerate after editing src/apple/lanes.blood or pkg/metal
make lint
make audit         # scan the Git index and history locally with Gitleaks
make source        # audit and archive the committed source with SHA-256
DRY_RUN=1 make prune
```

The [CLI](src/main.blood) dispatches into [training](src/train), the [decoder engine](src/engine), [Apple backends](src/apple), [run storage](src/runs), [fusion](src/fuse) and [services](src/service). The terminal UI lives in [src/ui](src/ui). The kernel compiler lives in [pkg/metal](pkg/metal).

## Licensing

The application is distributed under [MIT](LICENSE). See [third-party notices](NOTICE.md) for attribution and the terms covering included data and dependencies. Model weights and training datasets are separate. Check the terms of each model before downloading, using or sharing it or its derivatives.

When using the optional Neutrino-2 backend, **Powered by Neutrino, Fermion Research**. Its [model license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) has additional use and redistribution conditions.

The scope is text models and self-hosted training. Hosted accounts, billing, managed deployments, Python SDK execution, image inputs and arbitrary model plug-ins are outside this build.
