# FineWeb-Edu compute measurements

## Fixed workload

The [FineWeb-Edu 10BT sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
supplies whole documents from the first Parquet shard. Preparation checks the
source ranges, removes repeated IDs, URLs and text hashes across both splits,
and writes read-only files outside the checkout. The byte vocabulary is fixed.

| Split | Documents | JSONL bytes | UTF-8 text bytes | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Train | 8,178 | 40,000,000 | 38,598,345 | `9a2b9869b565fc5beb132e0479e2b30d6ea993797476c38ebaa26fe003c6beb4` |
| Validation | 224 | 1,000,000 | 961,928 | `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34` |

Seed 42 selects one UTF-8 aligned window per training document for 2,048
distinct documents. The training snapshot SHA-256 is
`e71c8234937e1777e0ee2222335cc4e1f4dc819e53c7556bc981b75fac956a78`.
The dense decoder has 25,966,080 parameters, eight layers, four 128-wide
heads, a 1,408-wide SwiGLU, and an untied 259-way output. Each of 1,024
updates uses two sequences of 512 next-token targets including EOS. Muon
and AdamW use WSD with 64 warmup steps and a peak rate of 0.0005.

Only the final export is scored. An independent FP32 MLX forward checks a
training prefix against Temper CPU inference before reading validation text.
Each document starts at BOS. Each subsequent 512-byte chunk takes the last
byte of the preceding chunk as context. BPB divides the summed NLL in nats
by `961928 * ln(2)`. Every text byte contributes once. Metadata, padding and
EOS contribute nothing. No validation text enters training or tokenizer fitting.

## Reproduction on Apple Silicon

Use the same harness in clean worktrees at the measured revisions. For B0,
copy the harness alone into `scripts/` at `4686783`. Install the project's
build dependencies, Apple's Metal toolchain and uv. Run preparation once.

```sh
uv run scripts/bench_nanogpt.py prepare
make aot
uv run scripts/bench_nanogpt.py b0
```

Rebuild with `make aot` at each subsequent revision and use `b1` or `b2`.
Receipts in `.build/wave4a/` include source, executable, harness, data and
export hashes. An existing receipt cannot be overwritten.

Throughput uses all optimizer-step times. Wall time includes startup,
checkpointing and export, with validation timed separately. MFU uses
`6 * parameters * input positions` over step time and the M4 Max FP32
peak of 12.926976 TFLOP/s, including for mixed-precision runs. This estimate
excludes optimizer work and rematerialization. Peak MiB is the training
worker's lifetime maximum physical footprint reported by Darwin.

## M4 Max receipts

| Run | Revision | BPB | tok/s | FP32 MFU | Peak MiB | Submissions/step | GPU ms/step | Wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | `4686783` | 2.274055685 | 1,001.138 | 1.206575% | 831.626 | 372 | 293.856 | 1,049.367 |
| B1 | `4375b27` | 2.274526222 | 10,893.730 | 13.129171% | 1,078.361 | 1 | 91.928 | 98.389 |

B1 delivered **10.8814× throughput** and **10.6654× wall-clock speedup**.
Validation NLL rose from 1,516,244.095093 to 1,516,557.829420 nats.
That is a small regression of 0.000470537 BPB on this one paired seed.
The corpus, windows, learning rates and token counts matched across all
1,024 optimizer steps. Scoring took 8.453 s for B0 and 9.078 s for B1.

| Per step | B0 | B1 |
| --- | ---: | ---: |
| Step ms | 1,022.836436 | 93.999027 |
| Upload bytes | 1,437,734,400 | 545,836 |
| Readback bytes | 908,091,392 | 12 |
| Peak scratch bytes | 19,398,656 | 391,397,120 |

Every B1 step submitted one command buffer. Resident state and retained
layer traces increased the worker peak by 246.734 MiB. The tape replays
layers that exceed its trace budget. Checkpoint writes stream from the
FP32 master weights and optimizer state.

## Precision and coverage

B1 uses FP16 projection panels with FP32 accumulation. The decoder config
can set `torch_dtype` to `bfloat16` or `float32`. Muon, the vocabulary
projection and its gradients stay in FP32. The optional `hidden_act` value
`relu2` selects `max(gate, 0)^2 * up`. Soft caps and z-loss use
`final_logit_softcapping` and `z_loss`. The benchmark uses SwiGLU with
both penalties off. Packed LFM3 convolutions and Qwen3.5 DeltaNet reset
at document boundaries. Custom DeltaNet key or value widths above 128
use the original implementation.

On 872 parameter probes the maximum first-pair and fitted-slope relative
errors were 0.00092108 and 0.00058027. The 2,048 × 512 FP32 Muon test
measured a Frobenius orthogonality residual of 0.0000139733.

| Cut cross-entropy, 64 rows | Max loss error | Max dX error | Max dW error | Dense bytes | Cut bytes | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V = 32,768 | 1.114e-5 | 1.818e-6 | 3.5763e-7 | 8,388,608 | 480,512 | 17.46× |
| V = 32,771, cap 1.5, z-loss 0.001 | 3.9944e-5 | 2.265e-6 | 5.9605e-7 | 8,389,376 | 481,536 | 17.42× |

The dense lower bound counts one FP32 logits matrix. The cut measurement
includes the input, token metadata, tile workspace and input gradient.
Both exclude the weights and parameter gradients.
