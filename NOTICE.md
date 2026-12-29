# Third-party notices

Temper is an independent project inspired by [Grad](https://github.com/gradiated/grad). It is built in Blood for Apple Silicon and Metal. Temper has no affiliation with or endorsement from Gradiated or Anomaly. Keep this file and the applicable license texts with redistributed copies.

## Application and references

- [Grad v0.12.1](https://github.com/Gradiated/grad/tree/d1ed79b7a402d4704c9d58d58848cc02ec8f5260) by Gradiated is the reference for the CLI and training monitor. This is a separate implementation in Blood, with local workspaces and self-hosted services. Copyright © 2026 Gradiated. [Original MIT notice](docs/Gradiated-LICENSE).
- [Blood v0.0.25](https://github.com/anomalyco/blood/tree/v0.0.25) by Anomaly supplies the language, runtime and packages pinned in `package.lock`. `src/apple/once.blood` adapts the one-shot block support from `pkg/objc/block.blood` for Core ML callbacks. Copyright © 2026 Anomaly. [MIT notice](docs/blood/LICENSE), [third-party notices](docs/blood/THIRD-PARTY-NOTICES.md) and [Unicode license](docs/blood/UNICODE-LICENSE.txt).
- [Inferrax](https://github.com/trapped/inferrax) by Erfan Zare Chavoshi provided a reference for Apple GPU kernels, model layouts and the native quantized decoder. Its algorithms were adapted to Blood. The separate Inferrax executable is used by optional integration checks. Copyright © 2026 Erfan Zare Chavoshi. [MIT notice](docs/Inferrax-LICENSE).
- [Transformers](https://github.com/huggingface/transformers) by the Hugging Face team and model contributors provided architecture references and independent tokenizer and forward-pass results. Temper implements those operations in Blood. [Apache License 2.0](docs/Apache-2.0-LICENSE).

## Model protocols and test data

The following sources are published under the [Apache License 2.0](docs/Apache-2.0-LICENSE). The chat renderers implement the text portions of the checkpoint templates, including required system messages and control tokens. The reduced BPE fixtures in `tests/fixtures` retain the byte alphabet, selected vocabulary entries, their merge order and required special tokens. They omit the rest of the tokenizer. The expected ID arrays describe the included example dialogues. These modifications are specific to Temper.

| Source | Use |
| --- | --- |
| [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen team | Chat protocols, reduced Qwen BPE fixtures and forward reference |
| [Muse-Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Meta | Recipient instructions, text and tool protocol, reduced Muse BPE fixture |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c), Thinking Machines Lab | Message protocol and the single reduced Inkling BPE fixture shared by both loop decoders |

## Optional runtime components

No downloaded checkpoint, full tokenizer, model adapter or proprietary runtime is included in this repository. Check the original model terms before use, training or redistribution. Model names and links in the catalog do not grant rights to the weights. Keep upstream licenses, notices and modification information with any checkpoint you share. An exported adapter may also be subject to those terms.

[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) is available separately under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/LICENSE). This also applies to the base model behind the [MLX community OptiQ conversion](https://huggingface.co/mlx-community/LFM3-1.7B-OptiQ-4bit). Review the commercial use and redistribution conditions before use. Preserve license and attribution notices and identify modified files when distributing derivatives. Temper implements the text protocol and decoder in Blood. Its letter and number boundary tables use [Unicode 18.0.0 data](https://www.unicode.org/Public/18.0.0/ucd/) under the [Unicode license](docs/blood/UNICODE-LICENSE.txt). Its independent reference checks use the [Transformers implementation](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py) by the Hugging Face team, copyright 2026, under [Apache 2.0](docs/Apache-2.0-LICENSE). No LFM3 weights, tokenizer files or Python model code are bundled.

**Powered by Neutrino, Fermion Research** when using the optional Neutrino-2 checkpoint. Its separately obtained weights and tokenizer have their own [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md). Review eligibility, commercial registration or licensing, acceptable use, attribution and distribution conditions before use. Benchmark results for Neutrino-2 identify Fermion Research as the model provider.

The macOS build links Apple's system frameworks, [MLX C](https://github.com/ml-explore/mlx-c) and [MLX](https://github.com/ml-explore/mlx). The optional worker bundle carries the MLX and MLX C MIT notices from the installed packages alongside its libraries. It also includes [notices for components compiled into MLX](docs/MLX-THIRD-PARTY-NOTICES.md), including Apple metal-cpp, pocketfft, V8 small vector, ThreadPool and math kernels. The application license does not replace third-party terms.
