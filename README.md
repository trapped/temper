<div align="center">

<img src="docs/assets/temper.svg" alt="Temper" width="340">

**Train, evaluate, and serve language models on your Mac.**

[Get started](#get-started) · [Training](docs/training.md) · [Metal compiler](pkg/metal/README.md) · [Validation](docs/validation.md) · [Security](SECURITY.md)

</div>

Temper is inspired by [Grad](https://github.com/gradiated/grad) and built in [Blood](https://github.com/anomalyco/blood) for Apple Silicon and Metal.

- **Train locally.** Run decoder LoRA, continued pretraining, DPO, or GRPO with a deterministic verifier. No account or Python runtime required.
- **Watch each update.** Track loss, validation, throughput, and GPU memory in the terminal. Resume a checkpoint or export the best adapter.
- **Use the result.** Chat with a run, fuse it into a checkpoint, or serve an OpenAI-compatible API. The same executable can train on a second Mac.
- **Write GPU kernels in Blood.** Compile to Metal Shading Language with `temper metal`, or embed a precompiled library in the trainer.

![Temper promotes the best checkpoint at step 55 of a 90-step training run](docs/assets/dashboard.svg)

## Get started

On an Apple Silicon Mac, install the Command Line Tools, [Homebrew](https://brew.sh), and [mise](https://mise.jdx.dev). Activate mise in your shell and run these commands from the repository root.

```sh
make setup
make install
export PATH="$HOME/.local/bin:$PATH"
temper doctor
```

Setup installs the pinned Blood toolchain and MLX C, fetches locked packages, and builds `.build/temper`. With Xcode’s Metal component installed, use `make install PROGRAM=.build/temper-aot` for the [precompiled build](pkg/metal/README.md#compile-the-trainer-ahead-of-time).

> **Developer preview.** Use a trusted, single-user Mac. The loopback servers have no authentication. Read [Security](SECURITY.md) before starting a service or handling private data.

### Quickstart

Train a tiny two-layer decoder offline, compare it with its starting weights, and export the selected adapter.

```sh
temper train -f examples/quickstart.yaml --device cpu
temper runs view support-sft
temper eval support-sft --baseline base
temper artifacts export support-sft --format mlx -o ./support-adapter
```

The example starts with random weights. For useful predictions, [fine-tune Qwen3.5 on support tickets](docs/training.md#classify-support-tickets). Runs live in `.temper/`. Set `TEMPER_HOME` to an absolute path to reuse a workspace across directories.

## Supported models

| Text model | Decoder support |
| --- | --- |
| Qwen3.5 · 0.8B, 2B, 4B, 9B, 27B | Dense models with Gated DeltaNet and full attention |
| [LiquidAI/LFM3-1.7B](docs/training.md#fine-tune-lfm3) | BF16 and affine Q4, gated short convolutions, sliding and full attention |
| Muse-Glimmer-1.5-30B | Global and sliding attention, separate reasoning and answer turns |
| Qwen4-35B-A3B | Linear and indexed attention, routed and shared experts |
| Inkling-2-Mini | Loop decoder with mixed-precision and MLX-quantized experts |
| Neutrino-2 | Native `neutrino-2-mac.weights` and tokenizer |

Use `temper models list` to check local availability or pass a checkpoint directory with `--model`. Metal is the default on macOS. [Device selection](docs/usage.md#devices) also covers MLX, Core ML with the Neural Engine, and CPU.

## Guides

- [Training recipes](docs/training.md) · [MLX-LM YAML](examples/muse-sft.yaml) · [GRPO and RLVR](docs/training.md#grpo-with-deterministic-verification)
- [Local workflows](docs/usage.md) · [Export and fusion](docs/usage.md#export-and-fuse) · [Remote training](docs/remote.md)
- [Quantize a checkpoint](docs/usage.md#quantize-a-checkpoint) · [Offline and online distillation](docs/posttrain-multipliers.md#offline-teacher-cache)
- [Train and verify speculative drafts](docs/speculative-drafts.md)
- [Blood to Metal](pkg/metal/README.md) · [Tests and benchmarks](docs/validation.md) · [Security and privacy](SECURITY.md)

## License

[MIT](LICENSE). Temper is independent of Gradiated and Anomaly. Neither organization endorses it. See the [original Grad license](docs/Gradiated-LICENSE) and [third-party notices](NOTICE.md). Model weights and datasets have separate terms.

**Powered by Neutrino, Fermion Research** when using [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md).
