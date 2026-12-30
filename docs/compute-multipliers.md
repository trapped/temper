# FineWeb-Edu compute measurements

## Corpus and byte-level baselines

The [FineWeb-Edu 10BT sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
supplies whole documents from the first Parquet shard. Preparation checks the
source ranges, removes repeated IDs, URLs and text hashes across both splits,
and writes read-only files outside the checkout. B0 and B1 use the same
byte vocabulary.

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

For B0 and B1 we score the final export. An independent FP32 MLX forward
checks a training prefix against Temper CPU inference before scoring.
Each document starts at BOS. Each subsequent 512-byte chunk takes the last
byte of the preceding chunk as context. BPB divides the summed NLL in nats
by `961928 * ln(2)`. Every text byte contributes once. Metadata, padding and
EOS contribute nothing. No validation text enters training or tokenizer fitting.

## Reproduction on Apple Silicon

Use clean source trees at the measured revisions. For B0, copy only
`scripts/bench_nanogpt.py` from `09423af` into `scripts/` at `4686783`.
Install the project's build dependencies, Apple's Metal toolchain and uv.
Run preparation once.

```sh
uv run scripts/bench_nanogpt.py prepare
make aot
uv run scripts/bench_nanogpt.py b0
```

Rebuild with `make aot` at `4375b27` and run the harness with `b1`. Then
rebuild at the merged revision and run `uv run scripts/bench_nanogpt.py b2`.
Keep the original `.build/wave4a/` directory, including B0 and B1 exports,
across checkouts. B2 scores both old exports again and verifies the results.
Receipts include source, executable, harness, data and export hashes.
An existing receipt cannot be overwritten.

Throughput uses all optimizer-step times. Wall time includes startup,
checkpointing and export, with validation timed separately. MFU uses
`6 * parameters * input positions` over step time and the M4 Max FP32
peak of 12.926976 TFLOP/s, including for mixed-precision runs. This estimate
excludes optimizer work and rematerialization. Peak MiB is the training
worker's lifetime maximum physical footprint reported by Darwin.

## M4 Max byte-level results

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

## SuperBPE comparison

Temper at `2cc9187` fitted each vocabulary on the 8,178 training documents
only (38,598,345 decoded bytes). The fits took 3.698 s and 4.072 s at 4,096
and 8,192 entries. Both include three reserved tokens. The transition
from word-bounded to cross-word merges occurred at 3,276 and 6,553
entries. The validation shard was opened only after the fits and all B2
training runs finished.

| Vocabulary | Tokenizer SHA-256 | Matched-token windows SHA-256 |
| ---: | --- | --- |
| 4,096 | `380aefd81ea2224685f0fd120264c82b203591c84f3dde0bf9fc36f8e6ee7b30` | `d24f32e2e4435d39dbbfd2119bb75479ed3a8496cf3e4f26cb4be9fd708c2d8b` |
| 8,192 | `8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9` | `1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417` |

Both comparisons use 1,024 updates and the B1 learning rates.

- **Matched bytes** uses the exact B1 snapshot, with two 512-byte windows
  per update. Each pair fits in one packed bin. Its masked document boundary
  costs one extra forward position per update.
- **Matched tokens** uses two 512-token windows per update. Both vocabularies
  use the same 2,048 distinct document IDs selected by seed 42. A candidate
  must yield a complete, losslessly re-encodable context at both sizes.
  Token boundaries change the start and end byte offsets. Each model sees
  more bytes per attention window than the byte decoder.

Tokens count supervised next-token labels. Each window uses the first text
token as context and adds EOS as its last target, so the count also equals
the number of text tokens. Training bytes exclude JSON syntax, control
tokens and tokenizer fitting. Temper and Hugging Face agreed on every
encoded ID and on the reconstructed text. The standalone exports were
checked against every training sequence, including its supervision mask.

The decoder body is unchanged. The two untied 512-wide vocabulary matrices
add 3,929,088 parameters at V=4,096 and 8,123,392 at V=8,192. Validation
uses a 512-token context, an independent FP32 scorer and the same 961,928
original text bytes for every model. BOS and continuation tokens provide
context only. Every validation text token contributes exactly once.

### Final exports at step 1,024

At fixed training bytes, SuperBPE finished sooner but raised BPB by
4.79% at V=4,096 and 6.70% at V=8,192 versus B1. At fixed tokens,
BPB fell by 6.63% and 8.72% respectively. The 8,192-entry model read
4.47× as much training text and had 31.28% more parameters than B1.
These single-seed comparisons measure the combined changes.

| Run | Parameters | Training tokens | UTF-8 bytes | Bytes/token | Wall s | Validation BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 · byte | 25,966,080 | 1,048,576 | 1,048,576 | 1.000000 | 1,049.367064 | 2.274055685 |
| B1 · byte | 25,966,080 | 1,048,576 | 1,048,576 | 1.000000 | 98.389435 | 2.274526222 |
| B2 · 4,096 · same bytes | 29,895,168 | 280,498 | 1,048,576 | 3.738266 | 76.314303 | 2.383395011 |
| B2 · 8,192 · same bytes | 34,089,472 | 238,735 | 1,048,576 | 4.392217 | 78.076840 | 2.426897023 |
| B2 · 4,096 · same tokens | 29,895,168 | 1,048,576 | 3,971,116 | 3.787151 | 112.030947 | 2.123725229 |
| B2 · 8,192 · same tokens | 34,089,472 | 1,048,576 | 4,691,881 | 4.474526 | 113.221800 | 2.076115931 |

Training wall time includes loading the tokenizer, training, the final
checkpoint and export. It excludes the separate tokenizer fit, window
selection, independent ID checks and validation. Each B2 update used
one Metal submission. The larger text windows change both the training
data budget and the amount of past text available at validation time.

| Run | Step tok/s | FP32 MFU | Peak MiB | Wall bytes/s | Validation tokens | Validation NLL (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 · byte | 1,001.138 | 1.206575% | 831.626 | 999.246 | 961,928 | 1,516,244.095093 |
| B1 · byte | 10,893.730 | 13.129171% | 1,078.361 | 10,657.404 | 961,928 | 1,516,557.829420 |
| B2 · 4,096 · same bytes | 3,768.262 | 5.247820% | 1,007.376 | 13,740.229 | 256,178 | 1,589,146.930390 |
| B2 · 8,192 · same bytes | 3,139.024 | 4.988019% | 1,071.892 | 13,430.052 | 218,130 | 1,618,152.231539 |
| B2 · 4,096 · same tokens | 9,511.728 | 13.198201% | 1,135.923 | 35,446.599 | 256,178 | 1,416,010.108762 |
| B2 · 8,192 · same tokens | 9,426.782 | 14.915508% | 1,200.158 | 41,439.732 | 218,130 | 1,384,266.243749 |

### Cost to reach the final B1 score

The target is B1’s final 2.274526222051 BPB. Separate full-context replays
saved checkpoints every 128 steps through step 2,048. The first 1,024
updates use the exact same windows and schedule as the timed runs.
All 91 weight tensors matched bit for bit at step 1,024. Subsequent
updates use fresh documents at the WSD floor. We scored this fixed grid
after training and report the first sampled hit, without interpolation.

| Vocab | Previous step / BPB | First hit / BPB | Tokens | UTF-8 bytes | Checkpoint s | Wall gain | With fit | Compute gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 512 / 2.318718082 | 640 / 2.266050422 | 655,360 | 2,485,690 | 67.778 | 1.4516× | 1.3765× | 1.3897× |
| 8,192 | 384 / 2.337753578 | 512 / 2.263669317 | 524,288 | 2,352,878 | 56.905 | 1.7290× | 1.6135× | 1.5234× |

Wall gain divides the B1 training wall time by time from launch to the
first qualifying checkpoint, including previous checkpoint writes.
Checkpoint timestamps were polled at 20 ms intervals. B1 includes final
export. B2 checkpoint times end before export. “With fit” charges
the full one-time tokenizer fit. Compute gain divides the B1 estimate
of 163.36445 TFLOP by the B2 estimate through the hit, using the actual
parameter count and input positions for each model. This compares to the
B1 endpoint. Its own first crossing was not measured. At the final
2,048-step probe, V=4,096 scored 2.031550032 BPB and V=8,192 scored
1.987876973 BPB.
