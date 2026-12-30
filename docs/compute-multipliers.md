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
