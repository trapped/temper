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

## B3 on M4 Max

### Reproduction

Keep the B2 receipts and both trained tokenizers in `.build/wave4a`.
Check out `dbd08fb` or its documentation-only successor, build with
`make aot` and run `uv run scripts/bench_nanogpt.py b3`. This takes
no data or model flags. The run writes `.build/wave5a/b3.json` and
refuses to overwrite a run directory.

An initial B2 launch was cancelled at step 205 to rename a checksum
constant flagged by the source audit. The executable, training data,
selection and benchmark settings were unchanged. We restarted the pair
before accessing validation. The two timed jobs ran B2 then B3.
The replays ran B3 then B2 with a checkpoint every 64 steps.
The scorer starts only after all four runs complete. Each replay must
match every timed step's loss, gradient norm, token count, LR and
FLOPs. The last checkpoint must match the standalone FP32 export.
B2 must also match its original training export byte for byte.

Both jobs use the same fixed 8,192-entry SuperBPE vocabulary and the
same 2,048 windows, with 1,048,576 next-token labels including EOS
and 4,691,881 UTF-8 bytes. The harness checks every input ID, label and
boundary mask. The evaluation uses 218,130 text tokens and all 961,928
validation bytes at exact vocabulary likelihood, excluding BOS, EOS and
padding. Scoring time is separate from training time.

B3 sets `block_attnres`, `depth_stacking` and `polar_express` to true
in `config.json` and uses the existing WSD schedule with a 0.001 peak
and 0.0001 floor. The rest of the model and optimizer settings match B2.
Only `block_attnres` is needed for inference. The two training options
are stored in the resumable recipe and stripped from the standalone
export. Defaults for older checkpoints and all CLI flags are unchanged.

B3 adds 16 learned 512-wide queries, with one depth read after each
sublayer, including the last read before the output norm. The first 409
updates train four layers with 21,243,392 active parameters. Update 410
copies these layers, queries and optimizer slots before the first
eight-layer forward. Every update uses one Metal submission. The MFU
calculation uses the active count at each update and 12.926976 TFLOP/s
FP32 peak. It omits optimizer work, depth read costs and recomputation.

### Same update and token budgets

| Run | Final parameters | BPB | NLL nats | Wall s | tok/s | FP32 MFU | Peak MiB | GPU ms/step | Submissions/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 original | 34,089,472 | 2.076115930845 | 1,384,266.243749 | 113.221800 | 9,426.782 | 14.915508% | 1,200.158 | 106.278115 | 1 |
| B2 paired | 34,089,472 | 2.076115930845 | 1,384,266.243749 | 112.478988 | 9,500.439 | 15.032052% | 1,201.205 | 105.475748 | 1 |
| B3 paired | 34,097,664 | 2.014318865718 | 1,343,062.575906 | 86.633112 | 12,393.617 | 16.661083% | 1,329.314 | 80.388487 | 1 |

B3 minus paired B2 is -0.061797065 BPB and -25.845875 s.
B3 uses 128.109 MiB more peak memory. Wall speedup is
1.298337× and throughput increases by a factor of
1.304531×. The estimated model work is 214.472413 TFLOP for B2
and 182.222504 TFLOP for B3. Each timed run averaged 577,568
upload bytes and 12 readback bytes per step. The independent scorer
agreed with the five leading Temper CPU logits on a 57-token prefix within
3.33733521e-06 for B2 and 7.53479004e-07 for B3.

Over steps 1–409, mean optimizer-step time was 106.188584 ms for B2
and 52.243254 ms for B3. Over 410–1,024 it was 108.845837 ms for B2
and 102.827057 ms for B3. At step 793, both B2 traces recorded one
non-stopping gradient warning (22.714289 against 18.247435). Neither B3
trace recorded a warning. The global clipping threshold was 1 throughout.

### First observed target crossings

The first hit is the earliest saved checkpoint at or below the target.
Times include launch and earlier checkpoint writes. We polled checkpoint
publication every 20 ms and did not interpolate. B1's threshold is
2.274526222051 BPB. B2's threshold is 2.076115930845 BPB.

| Run | Target | Previous step / BPB | First hit / BPB | Wall s | Tokens | UTF-8 bytes | Model TFLOP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | B1 | 448 / 2.297608824 | 512 / 2.263669317 | 63.651407 | 524,288 | 2,352,878 | 107.236207 |
| B3 | B1 | 320 / 2.296728653 | 384 / 2.267148870 | 23.614662 | 393,216 | 1,773,308 | 50.119450 |
| B2 | B2 | 960 / 2.093760782 | 1024 / 2.076115931 | 130.246978 | 1,048,576 | 4,691,881 | 214.472413 |
| B3 | B2 | 832 / 2.091641408 | 896 / 2.067467963 | 79.888677 | 917,504 | 4,106,321 | 155.407010 |

At the B1 target, paired B2/B3 ratios are 2.695419× for wall time
and 2.139613× for estimated model work.
At the B2 target, paired B2/B3 ratios are 1.630356× for wall time
and 1.380069× for estimated model work.

### Cumulative wall time to B1 quality

| Stage | Time basis | Wall s | Gain vs B0 |
| --- | --- | ---: | ---: |
| B0 | Original endpoint | 1,049.367064 | 1.000000× |
| B1 | Original endpoint | 98.389435 | 10.665445× |
| B2 | Original checkpoint at step 512 | 56.905363 | 18.440565× |
| B2 | Paired checkpoint at step 512 | 63.651407 | 16.486157× |
| B3 | Paired checkpoint at step 384 | 23.614662 | 44.437098× |

These ratios compare training wall times to the published B0 endpoint.
The original B0 and B1 runs had no intermediate probes. The B2 and B3
times include previous saves and stop before export. Tokenizer fitting,
validation and research runs are excluded. The original 128-step B2 grid
and the denser paired 64-step grid have different save overhead.
The original B2 probe at step 512 took 56.905363 s, or 2.409747×
the time of the B3 hit. Full replay wall times were 130.777602 s for
B2 and 94.321538 s for B3. B2 took longer per step in the replay.
The crossing times therefore reflect both save costs and system load.

### Paired trajectory

| Step | B2 BPB | B2 wall s | B3 layers | B3 BPB | B3 wall s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.714431098 | 8.105927 | 4 | 2.665815401 | 3.899524 |
| 128 | 2.654082457 | 15.929473 | 4 | 2.502149110 | 7.863609 |
| 192 | 2.547801664 | 23.791189 | 4 | 2.405118277 | 11.715354 |
| 256 | 2.450203859 | 31.680232 | 4 | 2.339649180 | 15.637068 |
| 320 | 2.382311829 | 39.647628 | 4 | 2.296728653 | 19.630964 |
| 384 | 2.337753578 | 47.673994 | 4 | 2.267148870 | 23.614662 |
| 448 | 2.297608824 | 55.574602 | 8 | 2.235092161 | 29.539673 |
| 512 | 2.263669317 | 63.651407 | 8 | 2.202719428 | 36.577642 |
| 576 | 2.238093401 | 71.608236 | 8 | 2.178750991 | 43.835637 |
| 640 | 2.207717450 | 79.626971 | 8 | 2.152547337 | 51.185090 |
| 704 | 2.185654313 | 87.564076 | 8 | 2.128121094 | 58.463589 |
| 768 | 2.166634900 | 95.604964 | 8 | 2.113732142 | 65.688691 |
| 832 | 2.146792256 | 103.903368 | 8 | 2.091641408 | 72.762316 |
| 896 | 2.122275171 | 111.908448 | 8 | 2.067467963 | 79.888677 |
| 960 | 2.093760782 | 120.938292 | 8 | 2.034104045 | 86.874063 |
| 1024 | 2.076115931 | 130.246978 | 8 | 2.014318866 | 93.857699 |

### SHA-256 receipts

| Artifact | SHA-256 |
| --- | --- |
| Frozen selection and trial hashes | `3f4e68d5c5b222953c47f0f59d4d1f9d4f9149d6173884fb755b104b75e679a0` |
| Tokenizer | `8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9` |
| Training windows | `1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417` |
| Historical AOT executable at `dbd08fb` (223 kernels, [current count](validation.md#core-checks)) | `a5aa24205c2a70caf27341233fa3487419de6ad2dd0e75e67ed37b73aba832e9` |
| B2 FP32 model | `27c0e059084e55d0531356bcebfdf8077f45ee639e208d40ac62040f5f0ba962` |
| B3 FP32 model | `1dfb4781b1e683558d47bf2e8cc3716d4eb5c2c261273c5fe22da1be4073212b` |
| Paired result | `a71d338631fa88a5b1ec03fe17b2b69b117537f4cfe19b18a778ab074c8f188d` |

## B3 ablations and numerical checks

### Selection protocol

Only the training shard is used for model selection. Rank its documents
by the SHA-256 of the UTF-8 string `42/{id}`. The original B2 selector
finds 4,096 full-context documents. The 512-update screens take its first
1,024 windows (2,352,878 text bytes). The frozen RHO-1 reference uses
windows 2,049–3,072. The selection set consists of the first 512 remaining
documents *outside all 4,096*, with 156,291 tokens and 692,226 text bytes.
These are held out of model training. B2's tokenizer had already seen the
whole training shard. No validation text enters this process.

| Training-only input | SHA-256 of JSONL |
| --- | --- |
| Screen | `be1038c129e757031d522281a0201325f9e0cf1549213d5064f905443db839ac` |
| Reference | `b03110f33e1aecd2c198a566ee60a4b6713707e0441ac0f4af4b00aa61aa79c1` |
| Selection | `fb8ac8741f961f864dd49115a67ed15c3a57eef165f8e42592c359c704599687` |

The short runs use 64 warmup steps and end WSD at step 512, so their
scores differ from the midpoint of the longer trajectory. The control
uses a peak of 0.0005, floor of 0.00005, global clip of 1 and decay of
0.01. In each group we run the unchanged recipe with the same executable.
All seven controls scored 2.243866363 selection BPB. Their exports have SHA-256
`867d935a69d2cbcdfb2abedc2f9a1e8342fb16d3f38fc369b7bb6e316f6a036f`.
Elapsed times include startup, a checkpoint and export. System load varied
substantially. The wall deltas below are observations on a single machine,
and small changes cannot be attributed reliably to the intervention.

### What changed in each screen

- **Optimizers.** The [Polar Express](https://arxiv.org/abs/2505.16932)
  tests compare the published five-map sequence, its four-map prefix
  and shorter quintic compositions designed for each budget. The latter
  use an equiripple fit on successively narrowed intervals with a 1%
  safety margin between steps. [NorMuon](https://arxiv.org/abs/2510.05491)
  tracks an EMA of squared update magnitudes across the longer dimension,
  then restores the matrix norm. The [ANVIL](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/optim/anvil.py)
  test isolates the two momentum estimates and sign-aligned decay on top
  of the original polar iteration. It uses a 0.98 slow decay and includes
  the slow estimate in the lookahead after 43% of the horizon. Sparse
  embeddings use no first moment and one second moment per active row.
  EMA and SWA average the last 20% of updates with a 30% LR floor.
- **Architecture.** QK RMS normalization is already on in B2. Removing
  it retains RoPE. The other comparisons zero both output projections
  in each residual block, use a squared-ReLU gate times the up projection,
  cap logits at 15, or apply a learned [sigmoid gate](https://arxiv.org/abs/2505.06708)
  per head after attention. Smear mixes in the preceding embedding within
  each document. The 4,194,304-parameter shared value table feeds the first
  and last attention blocks. The head gate adds 16,384 parameters.
  The U-Net and input skips use independent learned channel gains.
  [Block AttnRes](https://arxiv.org/abs/2603.15031) uses four sublayers
  per block. A learned query attends to RMS-normalized keys for completed
  block sums and the current partial sum, with the original sums as values.
- **Memory and targets.** The [Engram](https://arxiv.org/abs/2601.07372)
  variant hashes document-local bigrams and trigrams into disjoint halves
  of a 65,536 × 64 table, followed by a projection and a content gate
  for a total of 4,227,072 extra parameters.
  MTP shares the vocabulary projection and partition function between
  next-token and two-token prediction. The second target starts at 20%
  and fades to zero by cooldown. B2 already has separate input and
  output tables. We test permanent tying and a split at two thirds that
  copies weights and both Adam moments.
- **Schedules and data.** Warmup uses one 128-token sequence per step
  for the first eighth, two 256-token sequences for the next eighth,
  then two 512-token sequences. [RHO-1](https://arxiv.org/abs/2404.07965)
  retains the top 75% of current loss minus frozen reference loss per
  update, with a matching divisor. Shared sampled softmax forces all
  targets into the candidate set, samples distinct negatives, and uses
  2,048 then 4,096 classes before exact CCE in the final 20%. The corrected
  test subtracts log inclusion probability from negative logits.
  Depth stacking runs the first four layers for 40% of updates, then
  duplicates their weights and optimizer states into the upper half.

### Paired screens at 512 updates

Compare each candidate with its lettered control. The rate tests
scale the existing learning rate and floor together unless specified.
Lower is better for BPB and time. Deltas are candidate minus control.
The training-only selection scores determined what shipped. We scored
the saved exports on validation only after locking the recipe and
completing both full training trajectories. The validation columns are
retrospective measurements. They had no part in choosing settings.
The 54 scored runs produced 46 distinct exports by SHA-256. We scored
each distinct export once. A separate 55th run trained the RHO-1 reference.
All runs use a single seed. Repeating a deterministic run checks
reproducibility and gives no estimate of across-seed variation.

KEEP marks choices used in B3. We selected the architecture and learning
rate from the 16 combinations below. We also retained the three-step
minimax update and depth stacking. Both reduced wall time by over 10%
and improved selection BPB. The two-step fit was faster but worsened
selection BPB. Twin momentum improved selection BPB but added optimizer
state and elapsed time. We kept B2's untied head, QK norm, SwiGLU,
exact loss and 10% LR floor. We did not combine every isolated positive
effect with the winning cell. DROP marks exclusions from B3, including
alternatives that improved in isolation. Experimental implementations
of those alternatives are absent from this release.

| Control | Executable SHA-256 prefix | Wall s | Selection BPB | Val BPB |
| --- | --- | ---: | ---: | ---: |
| A | `5230b3a40445` | 51.925102 | 2.243866363 | 2.253873788 |
| B | `0addccf438e8` | 67.826991 | 2.243866363 | 2.253873788 |
| C | `7f9194dfe34a` | 71.726095 | 2.243866363 | 2.253873788 |
| D | `2c8534b1177b` | 69.198751 | 2.243866363 | 2.253873788 |
| E | `fa7d6e166481` | 69.169306 | 2.243866363 | 2.253873788 |
| D, repeat | `2c8534b1177b` | 70.311976 | 2.243866363 | 2.253873788 |
| E, repeat | `fa7d6e166481` | 61.425367 | 2.243866363 | 2.253873788 |

#### Optimizers and rates

| Candidate | Control | Selection BPB | Δ selection | Val BPB | Δ val | Wall s | Δ s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Both rates ×2 | A | 2.211116658 | -0.032749705 | 2.222146961 | -0.031726828 | 60.182919 | +8.257817 | KEEP |
| Both rates ×3 | B | 2.214452978 | -0.029413385 | 2.222723595 | -0.031150194 | 85.273623 | +17.446632 | DROP |
| Both rates ×4 | B | 2.238947633 | -0.004918730 | 2.248303616 | -0.005570173 | 72.679945 | +4.852954 | DROP |
| Muon only ×4 | B | 2.318233151 | +0.074366788 | 2.327778875 | +0.073905087 | 76.215926 | +8.388934 | DROP |
| Polar Express, published 5 | B | 2.240542221 | -0.003324142 | 2.250830734 | -0.003043055 | 71.965545 | +4.138554 | DROP |
| Polar Express, 4 of 5 | B | 2.247730424 | +0.003864062 | 2.257850211 | +0.003976422 | 60.224298 | -7.602693 | DROP |
| Minimax 4 | E | 2.243201630 | -0.000664732 | 2.252655227 | -0.001218562 | 58.534841 | -10.634464 | DROP |
| Minimax 3 | E | 2.243093633 | -0.000772730 | 2.251719241 | -0.002154548 | 55.577114 | -13.592192 | KEEP |
| Minimax 2 | E | 2.252395839 | +0.008529476 | 2.261991759 | +0.008117971 | 45.354263 | -23.815043 | DROP |
| NorMuon | B | 2.245173401 | +0.001307038 | 2.254843988 | +0.000970199 | 70.423118 | +2.596126 | DROP |
| ANVIL momentum + CWD | B | 2.235848945 | -0.008017418 | 2.246505264 | -0.007368525 | 73.508717 | +5.681726 | DROP |
| Sparse row Adam | B | 2.254732816 | +0.010866453 | 2.263849997 | +0.009976209 | 80.466642 | +12.639651 | DROP |
| Raise LR floor to 30% | A | 2.237584919 | -0.006281444 | 2.247193539 | -0.006680249 | 67.624156 | +15.699054 | DROP |
| Raised floor + EMA | B | 2.242871040 | -0.000995323 | 2.252804831 | -0.001068958 | 91.321577 | +23.494586 | DROP |
| Raised floor + SWA | B | 2.251547653 | +0.007681290 | 2.261254778 | +0.007380990 | 76.767304 | +8.940313 | DROP |

#### Architecture

| Candidate | Control | Selection BPB | Δ selection | Val BPB | Δ val | Wall s | Δ s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Disable QK norm | C | 2.236058391 | -0.007807972 | 2.246244283 | -0.007629506 | 71.454013 | -0.272082 | DROP |
| Zero output projections | C | 2.219769781 | -0.024096582 | 2.229817959 | -0.024055830 | 65.603020 | -6.123075 | DROP |
| Squared ReLU | A | 2.265955511 | +0.022089149 | 2.275649447 | +0.021775658 | 61.456650 | +9.531548 | DROP |
| Cap logits at 15 | A | 2.241074773 | -0.002791590 | 2.252878485 | -0.000995303 | 61.596676 | +9.671575 | DROP |
| Head gate | C | 2.208935589 | -0.034930774 | 2.222314880 | -0.031558908 | 70.014247 | -1.711848 | DROP |
| SmearGate | C | 2.263476842 | +0.019610479 | 2.272023084 | +0.018149296 | 68.811345 | -2.914749 | DROP |
| Value embeddings | C | 2.244323957 | +0.000457595 | 2.254478515 | +0.000604726 | 82.129024 | +10.402929 | DROP |
| U-Net skips | C | 2.235032427 | -0.008833936 | 2.246597222 | -0.007276567 | 66.168759 | -5.557336 | DROP |
| Input mixing | C | 2.237866323 | -0.006000040 | 2.250313586 | -0.003560202 | 63.644272 | -8.081823 | DROP |
| Block AttnRes | D | 2.178282767 | -0.065583596 | 2.192253515 | -0.061620274 | 72.149512 | +2.950762 | KEEP |

#### Memory and targets

| Candidate | Control | Selection BPB | Δ selection | Val BPB | Δ val | Wall s | Δ s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hashed bigrams + trigrams | D | 2.244369539 | +0.000503176 | 2.255160385 | +0.001286596 | 69.072129 | -0.126622 | DROP |
| Two-token prediction | D | 2.247036945 | +0.003170582 | 2.257900641 | +0.004026853 | 71.075679 | +1.876928 | DROP |
| Tie throughout | A | 2.261045623 | +0.017179260 | 2.269398958 | +0.015525170 | 70.425567 | +18.500465 | DROP |
| Untie at two thirds | D | 2.260430958 | +0.016564595 | 2.268397200 | +0.014523411 | 71.533693 | +2.334942 | DROP |

#### Schedules and data

| Candidate | Control | Selection BPB | Δ selection | Val BPB | Δ val | Wall s | Δ s | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sequence and batch warmup | D | 2.281384662 | +0.037518299 | 2.290476070 | +0.036602281 | 69.865746 | +0.666996 | DROP |
| RHO-1 incl. reference | D | 2.237683727 | -0.006182636 | 2.248739617 | -0.005134171 | 128.562428 | +59.363677 | DROP |
| Sampled softmax | D | 2.239451438 | -0.004414925 | 2.250843438 | -0.003030351 | 69.855838 | +0.657087 | DROP |
| Inclusion correction | D | 2.250630115 | +0.006763752 | 2.262091223 | +0.008217434 | 68.635343 | -0.563408 | DROP |
| GStack | D | 2.235832052 | -0.008034311 | 2.246977884 | -0.006895905 | 60.373179 | -8.825572 | KEEP |

The warmup schedule uses 434,176 supervised tokens instead of 524,288.
RHO-1 costs include 53.033819 s for the frozen reference and 6.922401 s
to score training examples. The resulting 524,288 FP32 losses have
SHA-256 `45428b9b6b05db7e35dc88f30d9d6f36ad2330d136616eed603e6a99eb73e0b1`.
Every model is scored using its exact next-token distribution.

### Architecture and learning rate interactions

We crossed Block AttnRes, the per-head gate, zero initialization and
the learning rate. The reference row uses the base rate with all three
options off. Deltas below are relative to that row. The two isolated
gate and zero cells reuse the C measurements. The other cells use E.
The repeated base-rate Block AttnRes and doubled-rate baseline runs
reproduced their earlier exports bit for bit.

| Rate | Block AttnRes | Gate | Zero | Selection BPB | Δ selection | Val BPB | Δ val | Wall s | Δ s | Decision |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1× | no | no | no | 2.243866363 | +0.000000000 | 2.253873788 | +0.000000000 | 69.169306 | +0.000000 | Control |
| 1× | no | yes | no | 2.208935589 | -0.034930774 | 2.222314880 | -0.031558908 | 70.014247 | +0.844941 | DROP |
| 1× | no | no | yes | 2.219769781 | -0.024096582 | 2.229817959 | -0.024055830 | 65.603020 | -3.566286 | DROP |
| 1× | no | yes | yes | 2.199656375 | -0.044209988 | 2.212323489 | -0.041550300 | 64.024248 | -5.145058 | DROP |
| 2× | no | no | no | 2.211116658 | -0.032749705 | 2.222146961 | -0.031726828 | 59.348502 | -9.820804 | DROP |
| 2× | no | yes | no | 2.205742927 | -0.038123436 | 2.219196655 | -0.034677133 | 63.880173 | -5.289132 | DROP |
| 2× | no | no | yes | 2.223527171 | -0.020339192 | 2.235237902 | -0.018635887 | 62.360704 | -6.808601 | DROP |
| 2× | no | yes | yes | 2.194366767 | -0.049499595 | 2.208667153 | -0.045206636 | 63.313968 | -5.855338 | DROP |
| 1× | yes | no | no | 2.178282767 | -0.065583596 | 2.192253515 | -0.061620274 | 63.575161 | -5.594144 | DROP |
| 1× | yes | yes | no | 2.182932494 | -0.060933869 | 2.197446470 | -0.056427318 | 63.626888 | -5.542418 | DROP |
| 1× | yes | no | yes | 2.164898729 | -0.078967634 | 2.179551997 | -0.074321791 | 62.211700 | -6.957606 | DROP |
| 1× | yes | yes | yes | 2.163727390 | -0.080138973 | 2.178606727 | -0.075267061 | 63.523805 | -5.645500 | DROP |
| 2× | yes | no | no | 2.156292436 | -0.087573927 | 2.171261326 | -0.082612463 | 62.829883 | -6.339422 | KEEP |
| 2× | yes | yes | no | 2.167196597 | -0.076669765 | 2.181966311 | -0.071907478 | 64.210355 | -4.958950 | DROP |
| 2× | yes | no | yes | 2.161675856 | -0.082190507 | 2.176052653 | -0.077821135 | 64.589591 | -4.579714 | DROP |
| 2× | yes | yes | yes | 2.157031141 | -0.086835222 | 2.171802606 | -0.082071182 | 66.550748 | -2.618558 | DROP |

The lowest selection BPB was 2.156292436. Adding the gate alone cost
0.010904162 BPB, zero initialization cost 0.005383420, and adding
both cost 0.000738705. The last gap is small and the simpler cell ran
3.720865 s faster. The same cell also led on retrospective validation
by 0.000541280 BPB. The two speed improvements were measured
individually and combined with this cell once for the 1,024-step run.
That final comparison measures the stack as a whole.

A second training-only check used the last 224 documents outside the
same 4,096 windows, with 822,733 text bytes and 183,039 tokens. Its
JSONL SHA-256 is `f605a55a816105641be231300ad3a0ac6bf9eec2a3bf508681f5af70915c4011`.
Against the 2.207889124 control, isolated Block AttnRes scored 2.145728123,
the gate 2.177578917, zero initialization 2.184432948, double LR
2.177371789 and depth stacking 2.200153825.

### Numerical checks

For each screen fixture we read the analytical FP32 gradients from the Metal tape and separately evaluated a NumPy FP64 forward on the exported probe tensors. The four-layer fixture uses width 32, two query heads, one KV head, two independent documents, 17 targets and 320 vocabulary entries. The memory fixture uses 128 buckets to exercise collisions. Each tensor has a normalized full-gradient probe and a largest-coordinate probe. Central differences use radii 0.00001 and 0.00002. The fitted slope weights their slopes 1 to 4. RHO-1 scores and sampled negatives are fixed for the perturbations.

| Fixture | Probes | Max first relative error | Max fitted relative error |
| --- | ---: | ---: | ---: |
| QK normalization | 94 | 1.1789203e-06 | 1.1789203e-06 |
| RoPE without QK normalization | 78 | 4.378989e-07 | 4.4603791e-07 |
| Soft cap | 94 | 1.0691125e-06 | 1.0691125e-06 |
| Squared ReLU | 94 | 1.4971726e-06 | 1.4989275e-06 |
| Smear | 96 | 9.1463629e-07 | 9.1260288e-07 |
| Head gate | 102 | 7.0955081e-07 | 7.1360578e-07 |
| Value embeddings | 96 | 1.3557315e-06 | 1.3545082e-06 |
| U-Net | 96 | 1.1179211e-06 | 1.1179211e-06 |
| Input mixing | 100 | 1.1776509e-06 | 1.1771622e-06 |
| Block AttnRes | 110 | 8.7077111e-07 | 8.7077111e-07 |
| Hashed memory | 98 | 1.2422957e-06 | 1.2397499e-06 |
| MTP | 94 | 1.2533341e-06 | 1.2533341e-06 |
| RHO-1 | 94 | 7.7045954e-07 | 7.7045954e-07 |
| Sampled softmax | 94 | 4.9875168e-07 | 5.0310085e-07 |
| Corrected sampled softmax | 94 | 6.2485777e-07 | 6.2940131e-07 |
| All | 1,434 | 1.4971726e-06 | 1.4989275e-06 |

LoRA checks on the full B3 export passed all 28 Metal probes in the
last two layers at rank 4. Maximum relative error was
0.00361867604 for the first pair and 0.0009397493 for the fitted slope.
The unchanged derivative gate limits both to 0.01. The four-layer
resume fixture used the same three options on CPU and Metal. On each
backend, resumes from steps 1, 2 and 3 matched uninterrupted training
through step 5 byte for byte for both the checkpoint and export.
Both standalone exports generated tokens and ran two steps of LoRA SFT.

## River-1 ablations on M4 Max

**Three-step per-head Polar Express with a 32-token local window won on
both seeds.** Every fourth layer attends to the full causal prefix. All
layers keep RoPE. The [decoder configuration](training.md#pretrain-a-hybrid-decoder)
uses B3's Block AttnRes, depth stacking and matrix-level Polar Express
for the feed-forward projections.

On held-out FineWeb-Edu, the change saved 0.023261 bits per byte on
seed 42 and 0.016756 on unseen seed 1337. Median training time fell
13.45% and 12.97% respectively at the same 1,024-update budget.
The recipe is opt-in. The default B3 configuration is unchanged.

### Held-out validation

Each score covers all 224 validation documents, 218,130 labels and
961,928 text bytes. Lower BPB is better. Δ is selected minus B3, computed
before rounding. Times are medians of three complete training runs on
the same M4 Max.

| Seed | B3 BPB | Selected BPB | Δ BPB | Paired 95% interval | B3 s | Selected s | Δ time |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 42 | 2.013731122090 | 1.990469699809 | -0.023261422281 | [-0.024773, -0.021779] | 79.882931 | 69.141089 | -13.45% |
| 1337 | 2.016169145322 | 1.999413575186 | -0.016755570137 | [-0.018702, -0.014820] | 83.516142 | 72.684168 | -12.97% |

| Seed | Recipe | Dormant | Below 25% | Mean ‖logits‖₂ | Three runs in seconds |
| ---: | --- | ---: | ---: | ---: | --- |
| 42 | B3 | 0 | 29 | 212.216507 | 72.871532, 79.937049, 79.882931 |
| 42 | Selected | 1 | 141 | 208.946854 | 68.889109, 69.141089, 69.327920 |
| 1337 | B3 | 0 | 18 | 216.738586 | 85.061627, 83.516142, 80.128757 |
| 1337 | Selected | 0 | 83 | 212.032150 | 77.395417, 71.694734, 72.684168 |

The selected models had one and zero dormant channels, respectively,
out of 11,264. More channels fell below a quarter of their layer’s
mean activation on both seeds. BPB improved even as this count rose.

The initial order was B3 then selected for seed 42, reversed for 1337.
We reversed the order for the second pair and restored it for the third.
Every repeated trajectory matched all 1,024 loss, gradient norm, LR and
token-count records and reproduced its first export byte for byte. Training
and scoring were separate. These wall times reflect one machine and include
checkpointing. Small timing differences can reflect system load.

### Zero-shot extrapolation after selection

Just two validation documents reached 4,096 tokens. Their aligned
targets cover 4,079 bytes. With two observations these bootstrap
intervals show only the range between documents.

| Seed | Recipe | 512 | 2,048 | 4,096 | 4,096 − 512 | Paired 95% interval for length change |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 42 | B3 | 2.258652494709 | 2.258378402683 | 2.267514438162 | +0.008861943452 | [+0.004635, +0.013591] |
| 42 | Selected | 2.241802354215 | 2.237780047419 | 2.237618627935 | -0.004183726280 | [-0.006907, -0.001136] |
| 42 | Δ vs B3 | -0.016850140494 | -0.020598355263 | -0.029895810227 | — | — |
| 1337 | B3 | 2.257801771122 | 2.253806044184 | 2.269495366294 | +0.011693595172 | [+0.008806, +0.014924] |
| 1337 | Selected | 2.244841164624 | 2.237875098718 | 2.238392004444 | -0.006449160180 | [-0.010101, -0.003186] |
| 1337 | Δ vs B3 | -0.012960606498 | -0.015930945465 | -0.031103361850 | — | — |

At 4,096 tokens the paired 95% intervals for selected minus B3 are
[-0.030726, -0.028966] for seed 42 and [-0.047712, -0.016260] for seed 1337.

We also reserved every remaining eligible long training-shard document
outside both the model training and selection sets. These 108 documents
provide 55,296 targets over 237,629 bytes. The B2 tokenizer had seen this text.

| Seed | Recipe | 512 | 2,048 | 4,096 | 4,096 − 512 | Paired 95% interval for length change |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 42 | B3 | 2.087081287108 | 2.095634634422 | 2.106490672651 | +0.019409385543 | [+0.015242, +0.024209] |
| 42 | Selected | 2.064193153374 | 2.061902658775 | 2.062933001551 | -0.001260151823 | [-0.002372, -0.000128] |
| 42 | Δ vs B3 | -0.022888133734 | -0.033731975647 | -0.043557671100 | — | — |
| 1337 | B3 | 2.088975448941 | 2.097954264230 | 2.108277881744 | +0.019302432803 | [+0.015365, +0.023982] |
| 1337 | Selected | 2.072785848353 | 2.069940439022 | 2.070520715256 | -0.002265133097 | [-0.003151, -0.001380] |
| 1337 | Δ vs B3 | -0.016189600588 | -0.028013825208 | -0.037757166488 | — | — |

At 4,096 tokens the paired 95% intervals for selected minus B3 are
[-0.048470, -0.039349] for seed 42 and [-0.043756, -0.032603] for seed 1337.

On the 108 reserved documents, the selected model used fewer bits for
the same targets at 4,096 positions than at 512 on both seeds. The gain
was small, 0.001260 BPB on seed 42 and 0.002265 on 1337. For both seeds,
the lowest BPB came at 2,048. Extending to 4,096 gave back part of that
gain. The test measures next-token prediction on long documents. It
does not establish retrieval accuracy at a particular distance.

### What stayed

The selection baseline is B3 rebuilt at `5410396`. The two 1,024-step
controls at the start and end of the grid produced identical weights,
losses, gradient norms, learning rates, token counts and model FLOPs.
We also trained B3 on **both seeds** using a separate build of the base
revision with the original 513-position limit. For each seed, all 1,024
steps matched the confirmation control on the quantities above, as did
the final weight digest. The older [published B3 run](#b3-on-m4-max) at
`dbd08fb` has a different digest. All deltas here use the fresh controls.

| Technique | Decision | Evidence on the seed-42 selection set |
| --- | --- | --- |
| Per-head Polar Express | **KEEP** | Three steps with hybrid attention won. Removing the per-head update cost 0.009377 BPB. Six steps with the original B3 attention improved BPB by 0.014913. Three steps with all-global attention spiked at update 793. |
| 3:1 local and global attention | **KEEP** | With global RoPE and W = 32, the layout alone improved short BPB by 0.014955. It uses Temper's existing layer types. |
| Global NoPE and clipped SSMax | DROP | At the selected window and step count, NoPE cost 0.002837 BPB and NoPE plus scaling cost 0.003583. RoPE also won on the 4,096-token targets. |
| Exclusive self-attention | DROP | BPB increased by 0.019226 alone and 0.004051 when added to the chosen combination. |
| MuonH | DROP | At 512 updates the projection reduced the mean logit norm from 205.113 to 195.947 and increased BPB by 0.024353. Adding PE3 did not recover it. |
| SwiGLU revival | DROP | B3 had no eligible slots. Exact splits on deliberately damaged models restored activity without a sustained BPB benefit. |
| Four-stream DS-mHC | DROP | At 512 updates it cost 0.016755 BPB and took 48.638 s versus 40.438 s for the paired Block AttnRes control. |
| Layer-zero router and reduction guards | **KEEP** | Near ties require FP32. Rejected gradients leave weights and optimizer state intact. The guard blocked an observed spike both before and after checkpoint restore. |

### Independent scoring checks

An independent CPU PyTorch FP64 decoder rescored all validation labels and
both sets of aligned suffixes at all three context lengths for all four
exports. The largest of 28 absolute BPB differences from the MLX FP32
scorer was 2.330e-07. For each checkpoint and length we also passed
one validation prefix through the real inference CLI. The CPU and Metal
top choices matched PyTorch on all 24 calls. The maximum absolute errors
over the five returned logits were 8.897e-05 on CPU and 8.987e-05 on Metal.

### Reproduce the retained recipe

Use Apple Silicon with Metal, the build dependencies and uv. Start with
the [read-only FineWeb-Edu shards](#reproduction-on-apple-silicon) used
above. The scripts use the AOT executable in the checkout. The FP64
check also supports CPU-only hosts with the required Python wheels.

```sh
make aot
uv run scripts/verify_river.py
uv run scripts/bench_river.py screen
uv run scripts/bench_river.py full
uv run scripts/bench_river.py confirm
```

Each benchmark stage refits both B2 vocabularies from training data and
requires the original 8,192-entry tokenizer and window hashes. It creates
a fresh directory under `.build/river-1/` and refuses to overwrite an
earlier run. `screen` replays the retained factors at 512 updates. `full`
compares B3 and the chosen combination on the training-only selection
sets at 1,024 updates. Only `confirm` opens validation, after all 12
training runs finish. Each stage records its revision, source and binary
hashes, effective configuration, per-step metrics, export hashes, timing,
per-document losses and paired differences.

The supplementary tables include experiments that were removed after
screening. Their receipts refer to the exact binaries used in each trial.
The released scripts reproduce the retained implementation.

### Selection and measurements

We adapted [River-1-Base](https://river.ai/river-1-base) to B3's dense
34,097,664-parameter decoder. All controlled comparisons used the same
M4 Max, tokenizer, 512-position training context, batch of two, WSD peak
0.001, floor 0.0001, 64 warmup steps, decay 0.01 and gradient clip 1.
The architecture still has four heads of width 128, eight layers and
1,408 SwiGLU channels per layer. DS-mHC is the one parameter-count
exception. Each run used one Metal submission per update. Wall time
includes startup, checkpointing and export. It excludes scoring.

The seed-42 screen used the training-only [selection protocol](#selection-protocol)
above. Each 512-update run finished its own WSD decay on the first
1,024 windows. Each 1,024-update run restarted from scratch, trained on
all 2,048 windows and doubled depth at update 410. Reseeding changed
initialization while keeping the examples and their order fixed. We scored
the same 512 selection documents, 156,291 text tokens and 692,226 bytes.
No training step used evaluation labels.

For zero-shot testing, we took the first 64 ranked training-shard documents
with at least 4,096 tokens outside both training budgets and the short
selection set. Within each document, the target was the same byte-aligned
512-token suffix at all three lengths. These 32,768 labels cover 139,336
bytes. We changed the available prefix, reset positions at the start of
each context and used no YaRN, retuning or further updates. Extending
the serving limit to 4,097 permits a 4,096-token probe plus a prediction.
We score documents separately. Whole-document BPB uses every text
token once, splits at 512, supplies one preceding token or BOS and excludes
padding, BOS and EOS from the loss. BPB is total NLL divided by
`ln(2) × UTF-8 bytes`.

Seed 42 determined the shortlist. At full budget we required improvements
over B3 on short documents and both extended contexts. We preferred a
lower 4,096 score than the same model's 512 suffix score. We ranked by
the mean of short-document and 4,096 BPB, preferring fewer changes and
cheaper updates within 0.001 BPB. Only B3 and the chosen combination
advanced to validation. Each 95% interval resamples paired documents
10,000 times and recomputes the ratio of sums. It measures text sampling
variation at a fixed seed. Two seeds cannot establish the distribution
over training runs.

### What the experiments changed

* **PE3 and PE6** apply Polar Express to each Q, K and V row group and to
  each O column group, transposing O around the operation. Each head
  gets its own Schatten-8 normalization. The outer learning-rate gain
  still uses the original matrix shape. PE3 uses B3's three minimax
  quintics on the initial interval [0.02, 1]. PE6 uses six on [0.001, 1].
  Both chains use a 1% inter-step margin. The batched Metal kernels reuse
  the third grid axis for heads and reproduce the separate-head exports.
* **MuonH** projects each hidden matrix after the Muon and decay update
  by multiplying by `‖W₀‖F / ‖Wnew‖F`. The radii travel with optimizer
  state through checkpoint restore and depth doubling. The largest relative
  radius errors across 56 matrices were 8.81e-8 alone and 7.71e-8 with
  PE3. This tests the hidden-matrix projection at fixed width. It does
  not establish μP transfer across widths.
* **XSA** removes the component along the current token's value before O.
  For `D = v·v + 1e-6`, `a = (o·v)/D` and upstream `g`, set
  `b = (g·v)/D`. Backpropagate `g − bv` through ordinary attention and
  add `−ag − bo + 2abv` directly to dV, summing over shared query heads.
* **R, N and S** use three local RoPE layers and one global layer,
  repeated twice. The number gives window W, including the current token.
  R keeps global RoPE, N removes it and S also multiplies global Q and its
  adjoint by `max(1, ((1 + (p + 1)/W)/3)^0.1)`. The zero-based position p
  resets for packed documents and continues across cached prefixes. At
  W = 2,048 the scale stays 1 through 4,096 positions. W = 512 and
  W = 2,048 therefore train identical weights here, but use different
  windows and scale factors at inference. “Scale off at test” holds the
  S weights fixed and removes only the inference multiplier.
* **DS-mHC** replaces Block AttnRes with four copies of the input and
  a mean readout. Following [mHC](https://arxiv.org/abs/2512.24880),
  each sublayer maps the RMS-normalized flattened streams to 24 values
  with learned gains initialized to 0.01. Pre-mixing uses sigmoid with
  bias −ln(3), post-mixing twice sigmoid with zero bias. Residual mixing
  exponentiates the scores with diagonal bias 2 and runs 20 FP32
  row-column Sinkhorn pairs. The pullback differentiates through all
  40 normalizations. This variant has 34,876,336 parameters.

### Dormancy and recovery

The diagnostic uses the first 32 training windows, 16,384 tokens, fixed
across runs. A channel is dormant when its mean absolute
`SiLU(Gx) × Ux` is below 10% of its layer mean. The tables count dormant
channels out of 11,264 and also report the count below 25%. The logit
statistic is the mean per-token L2 norm over the same examples. These
are diagnostics chosen for this comparison.

A quiet channel can still contribute to the output. Only a channel whose
gate row, up row or down column was exactly zero could be overwritten.
The undamaged control had no eligible slots at step 256. For the recovery
test, we zeroed every eighth gate and up row and corresponding down column
at initialization, trained to step 256 and ranked donors by activity on
the first 64 positions of a fixed training example. Both arms saved an
extra checkpoint there and continued for the remaining 256 updates.

For donor vectors `(G, U, D)` the split uses `(G, U, D/2)` and
`(G, 2U, D/4)`. Each copy contributes half the old function. The Muon
first moments scale by `(1/2, 1/2, 1)` and `(1/2, 1/4, 2)` respectively.
The projection matrices have no second moment. We checked every changed
coordinate and all untouched weights and optimizer slots in the paired
checkpoints. A 32-split unit case on CPU and Metal-backed storage changed
the FP32 reference logits by at most 3.5762787e-7 and mean loss by
1.80e-8. In the 1,408-split stress case, PyTorch FP64 reproduced the
same loss of 7.169831538755787 with maximum logit difference 8.89e-15.
The FP32 check changed loss from 7.169831552381345 to 7.169831541442930,
but its maximum logit difference was **1.9073486e-6**, above the 1e-6
limit. Dormancy fell from 1,410 to zero at the end of training and
selection BPB worsened. We dropped the intervention.

We also tried one donor in the final layer, a guarded search and earlier
interventions on four active layers. The guard tries the nearest
zero slot for each of the 16 most active donors, from the last layer
back to the first. It accepts at most one split per layer. It restores
both weights and moments if cumulative drift reaches 1e-6, mean loss
changes by at least 1e-7 or the two FP32 losses differ.

| Trial | Step | Splits | Max ∣Δ∣ FP64 | Max ∣Δ∣ FP32 | Loss before | Loss after | Next batch control | Next batch trial | Δ BPB vs damaged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All slots | 256 | 1,408 | 8.8818e-15 | 1.907349e-06 | 7.169831552381 | 7.169831541443 | 7.0624065 | 7.0624065 | +0.003005984398 |
| One slot | 256 | 1 | 6.2172e-15 | 1.430511e-06 | 7.169831552381 | 7.169831572207 | 7.0624065 | 7.0624065 | +0.000094735730 |
| Guarded | 256 | 0 | 0.0000e+00 | 0 | 7.169831552381 | 7.169831552381 | 7.0624065 | 7.0624065 | +0.000000000000 |
| At warmup | 64 | 704 | 7.9936e-15 | 1.192093e-06 | 7.888939024580 | 7.888939027201 | 8.149744 | 8.149744 | +0.002857662825 |
| Guard at warmup | 64 | 3 | 3.5527e-15 | 9.536743e-07 | 7.888939024580 | 7.888939020620 | 8.149744 | 8.149744 | +0.000269636714 |
| During warmup | 32 | 704 | 5.3291e-15 | 9.536743e-07 | 7.587086016866 | 7.587086024632 | 8.38784 | 8.387846 | +0.002873055592 |
| During warmup | 16 | 704 | 5.3291e-15 | 8.34465e-07 | 8.203039574125 | 8.203039575248 | 9.004295 | 9.004295 | +0.002254918875 |

Both maximum differences are over all logits on the fixed 64-position
probe. Loss before and after uses FP32 logits accumulated in FP64. Next
batch loss uses the actual Metal training kernels on fresh data before
another update. Dormant channels and recovered function are distinct
measurements. The guard can reject every proposed edit.

At step 16, all 704 splits passed the FP32 logit bound, the rounded
probe losses matched and the next training loss was identical. This
cut the final dormant count from 1,410 to 11, yet cost 0.002255 BPB
against the damaged control. Step 32 passed the same logit bound but
the next Metal loss changed by 0.000006. The guard accepted three
splits at step 64 and rolled back every candidate at step 256.

<details>
<summary>SHA-256 of paired optimizer checkpoints at the intervention</summary>

| Trial | Step | Control checkpoint | Split checkpoint |
| --- | --- | --- | --- |
| All slots | 256 | `703212eb2f8b93a6cc8a8f267efb7a1cf9293f9d2a70bf212be137064c77803a` | `5d1d73b00291348887b493e246d710e41e0a701d41430c4cb2810fafbadd365b` |
| One slot | 256 | `703212eb2f8b93a6cc8a8f267efb7a1cf9293f9d2a70bf212be137064c77803a` | `a4ca506df49a91c9252038024685da793af62744211b3f46f9c591020854ba89` |
| Guarded | 256 | `703212eb2f8b93a6cc8a8f267efb7a1cf9293f9d2a70bf212be137064c77803a` | `8f0438e3bfccc37cce3412ce476397df1ba41d3bd9c7a6bcea50318d46f1f4fb` |
| At warmup | 64 | `abfff9276f23ad69045bd543796ad49608aad974aec145b081aa6ee7e02c938e` | `321799bd56147a6c61ec29ac6c2deb923fdbeab15954bffb3186c0f2c36e0d9e` |
| Guard at warmup | 64 | `abfff9276f23ad69045bd543796ad49608aad974aec145b081aa6ee7e02c938e` | `93ebbf69d4532e6f9f18d37f88c7df272a579f9626273663b8b99333fc580fca` |
| During warmup | 32 | `ac6b749598899ab94e98a5c1375dcafb3cc2e9c56da49c8ca3f98707ecad31c6` | `8f1c6c981064ec957f8893d3189ccaca3fab0e75327bdb1c52031260d375536e` |
| During warmup | 16 | `762ad944b18f418b01421475bf61387ed6d98bc0206e5f01ca403199c3cc4729` | `ff6121a8fa165daca4da8f3e36563024cd886f47d0a31d4181099be51411b97a` |

</details>

### Full-budget selection on seed 42

These scores use the training-only selection documents. Each arm saw
1,048,576 training labels. The last three scores in each row use the
same 32,768 target tokens across prefix lengths.

| Recipe | Short BPB | Δ B3 | Wall s | Dormant | 512 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 | 2.000864878336 | +0.000000000000 | 79.657260 | 0 | 2.113277616111 | 2.119318223554 | 2.129254879412 |
| PE6 | 1.985952126170 | -0.014912752166 | 82.652178 | 0 | 2.099320144128 | 2.108197789125 | 2.120369209222 |
| PE3 | 1.988610416775 | -0.012254461561 | 80.042647 | 596 | 2.103639615468 | 2.143094075869 | 2.154251746793 |
| XSA | 2.020090592902 | +0.019225714566 | 77.955433 | 0 | 2.134133433996 | 2.140065133626 | 2.148105395609 |
| R32 | 1.985910028886 | -0.014954849450 | 77.127883 | 0 | 2.098677091531 | 2.095742274681 | 2.096801947636 |
| PE3 + R32 | 1.976533436117 | -0.024331442218 | 72.020606 | 1 | 2.091361281087 | 2.088072797724 | 2.089302871069 |
| PE6 + R32 | 1.977142126579 | -0.023722751756 | 75.092868 | 21 | 2.091580179888 | 2.088775853939 | 2.090156063758 |
| PE3 + N32 | 1.979370015989 | -0.021494862346 | 68.707912 | 47 | 2.093002567606 | 2.089166083008 | 2.089780260046 |
| PE3 + S32 | 1.980116892793 | -0.020747985542 | 68.472508 | 44 | 2.093086684240 | 2.089576381022 | 2.090417121395 |
| PE3 + R32 + XSA | 1.980584233571 | -0.020280644764 | 75.053110 | 0 | 2.095406055402 | 2.093397155261 | 2.094774661486 |

The next table subtracts **PE3 + R32** from each alternative. Positive Δ
means more bits for the same text. These intervals are descriptive after
selection. No correction for multiple comparisons was applied.

| Alternative | Δ short BPB | Paired 95% interval | Δ 4,096 BPB | Paired 95% interval |
| --- | ---: | --- | ---: | --- |
| B3 | +0.024331442218 | [+0.022999, +0.025651] | +0.039952008343 | [+0.035089, +0.045407] |
| PE6 | +0.009418690052 | [+0.008243, +0.010588] | +0.031066338153 | [+0.025895, +0.036746] |
| XSA | +0.043557156784 | [+0.042005, +0.045148] | +0.058802524541 | [+0.053415, +0.064873] |
| R32 | +0.009376592768 | [+0.008239, +0.010540] | +0.007499076567 | [+0.004752, +0.010187] |
| PE6 + R32 | +0.000608690462 | [-0.000172, +0.001422] | +0.000853192689 | [-0.000787, +0.002504] |
| PE3 + N32 | +0.002836579872 | [+0.001911, +0.003733] | +0.000477388977 | [-0.001634, +0.002632] |
| PE3 + S32 | +0.003583456676 | [+0.002678, +0.004502] | +0.001114250326 | [-0.001436, +0.003656] |
| PE3 + R32 + XSA | +0.004050797454 | [+0.002776, +0.005345] | +0.005471790417 | [+0.002425, +0.008628] |

The selected recipe averaged 2.032918153593 BPB across the short and
4,096-token measures. Its change from 512 to 4,096 was -0.002058410018
BPB with a paired interval of [-0.003230, -0.000719].

### Separating global position, scaling and local window size

Each comparison holds PE steps, the local window, the token stream and
the seed fixed. N − R removes global RoPE. S − N adds SSMax for both
training and inference. The last column changes only inference with
the same S weights, subtracting unscaled BPB from scaled BPB. Negative
values favor the change. All columns show Δ BPB.

| PE steps | W | N − R short | N − R 4,096 | S − N short | S − N 4,096 | Scale on − off at 4,096 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 8 | +0.004789340775 | +0.001648671889 | +0.001493255245 | +0.003636999189 | +0.000679748186 |
| 3 | 16 | +0.002752149064 | +0.001118392766 | +0.000771713052 | +0.002405793131 | +0.001073721391 |
| 3 | 32 | +0.002836579872 | +0.000477388977 | +0.000746876804 | +0.000636861349 | +0.000313695062 |
| 3 | 64 | +0.002743929978 | +0.001442493390 | -0.000504368921 | +0.000496701482 | +0.000918603477 |
| 6 | 8 | +0.004216069556 | +0.002600395998 | +0.000942401220 | +0.001211464273 | -0.000037579049 |
| 6 | 16 | +0.001970752932 | -0.000087233912 | +0.000711534323 | +0.001605761116 | +0.001053185668 |
| 6 | 32 | +0.000606740437 | +0.001101716028 | +0.002055302771 | -0.000356606140 | +0.000809927011 |
| 6 | 64 | +0.002336769782 | +0.000932652668 | +0.001288301797 | +0.001574838701 | +0.000748828908 |

Across the four windows and both polynomial lengths, global RoPE beat
NoPE plus SSMax on short documents in all eight matched comparisons
and on 4,096-token prefixes in all eight. NoPE without scaling beat
global RoPE once at 4,096, by 0.000087 BPB. Adding the clipped scale
increased BPB in seven out of eight comparisons at each length. These
are correlated tests on one training seed.

The initial 512-update grid included windows from 8 through 2,048.
The first 1,024-update grid used the lowest short-screen scores for
each combination of per-head step count and XSA with the scaled hybrid.
We completed the position comparisons at W = 8, 16, 32 and 64 and
tested the leading layout with and without per-head updates and XSA.
The recipe was frozen after these checks, before scoring validation
or training seed 1337.

Across all 13 full-budget S checkpoints, disabling just the global query
scale at inference improved 4,096-token BPB in 11. All 13 measurements
are included below. The largest gain from leaving it on was 0.000082
BPB. This isolates the inference effect from the changed training path.

### Numerical checks and failure handling

We captured CPU and Metal gradients on packed pairs with 17 predicted
labels. A separate PyTorch FP64 model rebuilt the causal and document
masks, rotations, normalization, attention, SwiGLU, depth reads and
loss. For each trainable tensor we checked the full gradient and its
largest-magnitude coordinate against symmetric loss differences at
1e-5 and 2e-5. The FD columns show the larger relative error from the
first pair and a slope fit weighted by squared radius. L2 measures the
relative norm of the full tensor error against autograd. The update
column is the larger absolute error across devices for all 28 Muon
matrices, including momentum, clipping, decay and scaling. We applied
the scalar quintics to FP64 singular values independently of the
production Gram products. Optimizer variants change the update rule,
so an unchanged loss derivative alone would give incomplete coverage.

The smaller fixture has four layers of width 32. The wider fixture has
width 256 and the same 128-channel head size as B3. The tests include
ordinary and shared KV heads. The native tests also cover a zero head,
unequal head norms, output columns, partial tiles and heads wider than
the model dimension. The end-to-end replay checks the shallow-to-deep
transition and export separately from finite differences.

The layer-zero MoE regression uses 32 rows, inputs and experts to exercise
the accelerated projection. A margin of 0.0002 in the input for half the
rows and in the router weights for the rest makes expert 1 win all 32
decisions in FP32. Rounding those operands to BF16 or FP16 produces a tie
and selects expert 0. The test locks the existing precision on CPU and
Metal without changing model weights.

The safety gate uses the joint gradient norm after accumulation and
normalization, before clipping. It rejects nonfinite norms and values at
or above 1,000. After four observations, dense pretraining uses the
smaller of 1,000 and `max(10, 10 × recent mean)`, using the health window
saved in the checkpoint. Packed and streamed optimizers check the joint
norm of their update or slot against the absolute ceiling. On Metal the
reduction returns both the measured norm and a zero scale on rejection.
The same submission guards writes to weights, moments and packed codes
and scales. Tests inject NaN, infinity, overflow and finite spikes. A
worker test also checks that a rejected first step publishes no metric,
checkpoint or exported model.

A sparse test also injects a finite spike into the loss callback on a
four-layer bank. After rejection it reopens every layer and checks the
step, routing bias, weights, gradients, packed codes and scales against
the original RAM model. The CPU path stages its balancing bias only after
the optimizer accepts the slot.

The full-budget standalone PE3 run hit the previous gradient warning
on update 793. The screening binary had an absolute cap and recorded
a warning at the adaptive threshold. The guard used for confirmation
enforces that threshold before updating. In a separate replay, the first
792 losses and gradient norms matched and both the original run and
resume from the step-792 checkpoint rejected step 793. Neither exported
a model or recorded a metric for the rejected step.

The reported error was `Pretraining gradient spike after reduction (norm 19.667458, limit 11.0139265)`.

Step-792 checkpoint SHA-256 was
`113049decae1fe9a20d27aec5d18998bbc1ab777c5cb33748a38f32f0e522fbc`.

An additional packed two-step check crossed all three global position
settings, XSA on and off, PE3 and PE6, and CPU and Metal. It recovered
the gradients from consecutive first moments. Across these
2,640 probes the maximum FD error was 1.881e-06, maximum tensor L2 error
was 1.698e-06 and maximum update error was 2.350e-08.

<details>
<summary>FP64 checks on ablations, including discarded candidates</summary>

| Recipe | Head width | KV heads | Probes/device | CPU FD | Metal FD | CPU L2 | Metal L2 | Max update error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 | 16 | 2 | 110 | 9.807e-07 | 6.251e-07 | 1.016e-06 | 9.972e-07 | 1.224e-08 |
| PE3 | 16 | 2 | 110 | 9.807e-07 | 6.251e-07 | 1.016e-06 | 9.972e-07 | 1.224e-08 |
| PE6 | 16 | 2 | 110 | 9.807e-07 | 6.251e-07 | 1.016e-06 | 9.972e-07 | 5.414e-08 |
| MuonH | 16 | 2 | 110 | 9.807e-07 | 6.251e-07 | 1.016e-06 | 9.972e-07 | 3.262e-08 |
| PE3 + MuonH | 16 | 2 | 110 | 9.807e-07 | 6.251e-07 | 1.016e-06 | 9.972e-07 | 2.685e-08 |
| XSA | 16 | 2 | 110 | 7.185e-07 | 9.908e-07 | 8.612e-07 | 1.335e-06 | 1.455e-08 |
| S2 | 16 | 2 | 110 | 4.703e-07 | 7.897e-07 | 6.691e-07 | 9.894e-07 | 1.145e-08 |
| S2 + XSA | 16 | 2 | 110 | 7.574e-07 | 1.174e-06 | 9.545e-07 | 1.418e-06 | 2.620e-08 |
| After split | 16 | 2 | 110 | 4.893e-07 | 1.627e-06 | 8.466e-07 | 1.224e-06 | 1.595e-08 |
| DS-mHC | 16 | 2 | 142 | 1.047e-05 | 1.460e-05 | 1.122e-05 | 1.463e-05 | 1.454e-08 |
| XSA | 16 | 1 | 110 | 9.736e-07 | 9.707e-07 | 1.886e-06 | 1.569e-06 | 1.238e-08 |
| S2 | 16 | 1 | 110 | 8.943e-07 | 1.067e-06 | 6.862e-07 | 1.395e-06 | 1.184e-08 |
| S2 + XSA | 16 | 1 | 110 | 1.418e-06 | 1.349e-06 | 1.064e-06 | 1.523e-06 | 1.223e-08 |
| S2 + PE3 | 16 | 2 | 110 | 4.703e-07 | 7.897e-07 | 6.691e-07 | 9.894e-07 | 1.125e-08 |
| S2 + PE3 | 16 | 1 | 110 | 8.943e-07 | 1.067e-06 | 6.862e-07 | 1.395e-06 | 1.266e-08 |
| S2 + PE6 | 16 | 2 | 110 | 4.703e-07 | 7.897e-07 | 6.691e-07 | 9.894e-07 | 1.110e-07 |
| S2 + PE6 | 16 | 1 | 110 | 8.943e-07 | 1.067e-06 | 6.862e-07 | 1.395e-06 | 8.993e-08 |
| S2 + PE3 | 128 | 1 | 110 | 5.486e-07 | 1.760e-06 | 8.768e-07 | 2.086e-06 | 2.807e-08 |
| S2 + PE6 | 128 | 2 | 110 | 4.981e-07 | 1.465e-06 | 9.875e-07 | 2.351e-06 | 1.065e-07 |
| S2 + PE3 + XSA | 128 | 1 | 110 | 1.192e-06 | 2.457e-06 | 1.250e-06 | 2.898e-06 | 2.492e-08 |
| S2 + PE6 + XSA | 128 | 2 | 110 | 8.867e-07 | 2.399e-06 | 2.072e-06 | 3.494e-06 | 1.108e-07 |

</details>

The released `scripts/verify_river.py` checks the retained implementation
through the training CLI. It requires two healthy updates, two packed
documents, 110 gradient probes and all 28 Muon matrices per case.

| Device | Steps per head | Loss error | Max FD | Max L2 | Max update |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu | 3 | 1.573e-07 | 6.689e-07 | 6.437e-07 | 7.992e-09 |
| cpu | 6 | 1.733e-07 | 5.236e-07 | 6.789e-07 | 1.851e-08 |
| metal | 3 | 1.611e-07 | 7.098e-07 | 8.751e-07 | 8.185e-09 |
| metal | 6 | 1.359e-07 | 6.077e-07 | 1.051e-06 | 1.857e-08 |

### Run ledger and SHA-256 receipts

The ledger covers 118 seed-42 selection runs and 91 distinct weight
files. Δ B3 always uses the same update budget. All clocks are wall
seconds. Repeated controls show timing variation. The damaged controls
include the same extra checkpoints as their corresponding interventions.
Ablation denotes a component of the chosen recipe tested in isolation.
KEEP for PE6 alone is based on selection data with unchanged B3 attention.
Only B3 and the chosen combination received held-out confirmation.
The suffix table includes all hybrid runs and every distinct full-budget
recipe. A repeated weight digest can have more than one score when
the inference configuration changes.

<details>
<summary>SHA-256 receipts for the locked confirmation</summary>

The benchmark used code revision `e870238e5087ac9531df0081a3c849823e99fc22`. The selection lock
records the winning configuration, its seed-42 export digest and the
ranking of eligible recipes before the two-seed confirmation.

| Artifact | SHA-256 |
| --- | --- |
| SuperBPE 8,192 | `8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9` |
| Full training windows | `1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417` |
| Short training windows | `be1038c129e757031d522281a0201325f9e0cf1549213d5064f905443db839ac` |
| Short selection docs | `fb8ac8741f961f864dd49115a67ed15c3a57eef165f8e42592c359c704599687` |
| Training shard | `9a2b9869b565fc5beb132e0479e2b30d6ea993797476c38ebaa26fe003c6beb4` |
| Validation shard | `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34` |
| Validation token IDs | `18225260213319ac48ff6df6d95e24b83af60b0e464de57621e2ee3a67e27ae4` |
| Validation suffix IDs | `e439d3b9025940e39a96a88647cdf1c0dbd10a7d20057124b803e680b914dbfe` |
| Long selection JSONL | `95f8be8296d430867c13138686160d0adfe41ed5992ca493ba40b4ff9d8fa9a5` |
| Long selection suffix IDs | `55e2a4e4b6b5b83a31579baadb98c32a0918fe274adc22cdaffc372bccc27331` |
| Reserved JSONL | `9903a49d5c44098cf1d496ae0cba0dda6feb3fd97215d1cdceda0a5ab83b52e8` |
| Reserved suffix IDs | `100019a2b9d374a5ff7fc710f3713f08092f28f5bc6cb7a49cb3dced7ec61988` |
| Selection rule | `1957c250a9b121bb9c74ff4d0ed396291862de09b9b93aeffe433a6a89d4f956` |
| Initial full-budget plan | `08aab70e932027635fe350615e2404e003c4b48a0399484daf46afad04966753` |
| Selection run ledger | `5587e372b4802405ced3c8513673b1321dd66c7492bc8f63866c670a3a20795d` |
| Selection lock | `99a9fb0ff87420ffeb3f73eea70dfc5616205992fea879dcec0249aadccad200` |
| Training and scoring lock | `a38f0f9a6eb4de278d23b9d7dc00c1182aa01c227a48cdb499b3ae7d2d563f73` |
| AOT executable | `6e664bd7743b2c751d3fd14e4f316586eb30b59298af4444bc53a186fb8f3bea` |
| Base replay executable | `c46949a1ad6d8b2c6462cea5f037e7f8eae8ed9a6f653a15da91b3cddf105d91` |
| FP64 check script | `d94773638404ca7332085271dbda888dad6668b5c29fe37ce5f9d8a68502d439` |
| bench_frontier.py | `cccdc6370789971a560226373011982c07cb2dedb1970534b703cd754c56f382` |
| bench_nanogpt.py | `7b9d6a24bab8cb6364d56a595a31d7bc0534103474a8dcac27e9b0048ca4c401` |
| bench_river.py | `b58eb1d8988c824ede46077b70d74c738d5ca0e9b45686495f4abfba5f7d1a5b` |
| bench_superbpe.py | `e231c4d16ee2ae7bf151ac5c98fba8d46f49d25ffeaf74f518c4f40a3983791b` |

| Seed | Recipe | FP32 weights SHA-256 |
| --- | --- | --- |
| 42 | B3 | `2573298bf610536ff56ac4f8002fa0546fed31acf130f347df97a9fb325d9b21` |
| 42 | Selected | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |
| 1337 | B3 | `bc6ada373b92664cfb4ec7227d0a5a05da2fd8242f82d1b377cb5b8e445f435b` |
| 1337 | Selected | `b3b26e4700e675d989f28df2c27063b959f507443b6afc650b5d5a0ff93de4ac` |

| Run | Scoring receipt SHA-256 |
| --- | --- |
| 42 B3 | `f5a93d8c266b62cede7067db46dd4fbe542c6eab221e9491c134ac8e8f387617` |
| 42 selected | `3456ba09c49530bbd8cca3d232315838a817032dca0af69c6539da71dfd869e9` |
| 1337 B3 | `24cdd9711aaf708931d12aa474c9eee60f8945a5bb5a9b5db2be4a664bcb57ed` |
| 1337 selected | `7bd32bab6f66b285530d6bc2d64c6129d6a0ca8189e75addfbebf9d612e31278` |

</details>

<details>
<summary>Replays of the retained code on the training-only selection splits</summary>

| Steps | Recipe | BPB | Δ B3 | Dormant | Below 25% | Mean ‖logits‖₂ | Wall s | FP32 weights SHA-256 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 | b3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 36.271038 | `d535b854710e4ace34adf526d57a177c6b54ab70783f4b6ee2f1fab04d5f79e5` |
| 512 | head3 | 2.155467929098 | -0.010275396085 | 0 | 13 | 201.945663 | 34.430390 | `0be80a6867b382a3e422742b6e3e503eb53cfcb9e5f0c9c3fd8f33365b409db4` |
| 512 | head6 | 2.154893334234 | -0.010849990949 | 0 | 45 | 202.132507 | 38.422164 | `8004c9824a2be62450fde6b99d69aeab1dd40f4c187d8b29f5314a7bda38d404` |
| 512 | hybrid | 2.146503560249 | -0.019239764934 | 0 | 36 | 200.833267 | 41.100830 | `2023a0e28f44934793cc28f7ca2c0ad184385326ce58819858716b99129a0f37` |
| 512 | river | 2.140220173413 | -0.025523151770 | 0 | 55 | 199.374680 | 39.724541 | `7632ee10236606023be84b87bcdd27e95eced0650d9d2ab50b00001b6b7aaded` |
| 1024 | b3 | 2.000864878336 | +0.000000000000 | 0 | 29 | 212.216507 | 72.697513 | `2573298bf610536ff56ac4f8002fa0546fed31acf130f347df97a9fb325d9b21` |
| 1024 | river | 1.976533436117 | -0.024331442218 | 1 | 141 | 208.946854 | 64.249257 | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |

</details>

<details>
<summary>All 78 seed-42 selection runs at 512 updates</summary>

| Run | Build | Recipe | BPB | Δ B3 | Dormant | Below 25% | ‖logits‖₂ | Wall s | Export | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1.01 | T0 | B3 at main | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 36.166313 | E00 | Control |
| 1.02 | T1 | B3 + guard | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 36.212743 | E00 | KEEP |
| 1.03 | T2 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 36.193822 | E00 | Control |
| 1.04 | T2 | PE3 | 2.155467929098 | -0.010275396085 | 0 | 13 | 201.945663 | 39.986906 | E01 | DROP alone |
| 1.05 | T2 | PE6 | 2.154893334234 | -0.010849990949 | 0 | 45 | 202.132507 | 48.953445 | E02 | KEEP |
| 1.06 | T2 | MuonH | 2.190096002614 | +0.024352677431 | 0 | 2 | 195.946869 | 38.934075 | E03 | DROP |
| 1.07 | T2 | PE3 + MuonH | 2.190505510490 | +0.024762185307 | 0 | 8 | 194.796234 | 45.636073 | E04 | DROP |
| 1.08 | T2 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 41.131857 | E00 | Control |
| 1.09 | T3 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 42.284275 | E00 | Control |
| 1.10 | T3 | XSA | 2.173131172966 | +0.007387847783 | 0 | 37 | 208.758636 | 38.057653 | E05 | DROP |
| 1.11 | T3 | S128 | 2.159899991107 | -0.005843334076 | 0 | 82 | 204.135193 | 39.439496 | E06 | DROP |
| 1.12 | T3 | S256 | 2.167102615695 | +0.001359290512 | 0 | 262 | 205.223221 | 40.332931 | E07 | DROP |
| 1.13 | T3 | S512 | 2.171271695214 | +0.005528370031 | 0 | 169 | 204.223312 | 39.700493 | E08 | DROP |
| 1.14 | T3 | S128 + XSA | 2.159955021640 | -0.005788303543 | 0 | 11 | 206.572723 | 38.828485 | E09 | DROP |
| 1.15 | T3 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.192246 | E00 | Control |
| 1.16 | T4 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 42.042700 | E00 | Control |
| 1.17 | T4 | natural split | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 39.798774 | E00 | DROP |
| 1.18 | T4 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 40.260731 | E10 | Control |
| 1.19 | T4 | 12.5% zero + step 256 split | 2.172081782676 | +0.006338457493 | 0 | 309 | 203.341980 | 41.934815 | E11 | DROP |
| 1.20 | T4 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.834419 | E00 | Control |
| 1.21 | T4 | PE3 | 2.155467929098 | -0.010275396085 | 0 | 13 | 201.945663 | 43.701996 | E01 | DROP alone |
| 1.22 | T4 | PE6 | 2.154893334234 | -0.010849990949 | 0 | 45 | 202.132507 | 43.497008 | E02 | KEEP |
| 1.23 | T4 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.332614 | E00 | Control |
| 1.24 | T5 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.437746 | E00 | Control |
| 1.25 | T5 | DS-mHC | 2.182498817037 | +0.016755491854 | 0 | 1 | 200.189301 | 48.638301 | E12 | DROP |
| 1.26 | T5 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 42.821149 | E00 | Control |
| 1.27 | T6 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.695724 | E00 | Control |
| 1.28 | T6 | R128 | 2.160075994839 | -0.005667330344 | 0 | 60 | 203.280350 | 46.178938 | E13 | DROP |
| 1.29 | T6 | N128 | 2.160191372592 | -0.005551952591 | 0 | 124 | 204.118317 | 40.225333 | E14 | DROP |
| 1.30 | T6 | PE3 + S128 | 2.150040750768 | -0.015702574415 | 0 | 17 | 199.493286 | 35.179169 | E15 | DROP |
| 1.31 | T6 | PE6 + S128 | 2.150877518975 | -0.014865806209 | 0 | 15 | 199.688080 | 37.501292 | E16 | DROP |
| 1.32 | T6 | PE3 + N128 | 2.151200439143 | -0.014542886040 | 0 | 12 | 199.129395 | 35.676734 | E17 | DROP |
| 1.33 | T6 | PE6 + N128 | 2.150769338741 | -0.014973986442 | 0 | 15 | 199.593842 | 39.544395 | E18 | DROP |
| 1.34 | T6 | PE3 + R128 | 2.149881321142 | -0.015862004041 | 0 | 9 | 200.285843 | 36.621086 | E19 | DROP |
| 1.35 | T6 | S64 | 2.151474041443 | -0.014269283740 | 0 | 33 | 203.075729 | 40.600172 | E20 | DROP |
| 1.36 | T6 | PE3 + S64 | 2.145306947668 | -0.020436377516 | 4 | 262 | 198.945343 | 37.526283 | E21 | DROP |
| 1.37 | T6 | PE6 + S64 | 2.145415109838 | -0.020328215346 | 0 | 193 | 199.185394 | 37.070719 | E22 | DROP |
| 1.38 | T6 | PE3 + S256 | 2.158631718604 | -0.007111606579 | 0 | 69 | 202.356796 | 44.357239 | E23 | DROP |
| 1.39 | T6 | PE3 + S128 + XSA | 2.147075869547 | -0.018667455636 | 0 | 6 | 206.396729 | 35.316982 | E24 | DROP |
| 1.40 | T6 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 41.641185 | E00 | Control |
| 1.41 | T6 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 37.960053 | E00 | Control |
| 1.42 | T6 | S2048 | 2.171271695214 | +0.005528370031 | 0 | 169 | 204.223312 | 41.511475 | E08 | DROP |
| 1.43 | T6 | PE3 + S32 | 2.142313973711 | -0.023429351473 | 0 | 160 | 199.978546 | 34.438859 | E25 | DROP |
| 1.44 | T6 | PE6 + S32 | 2.142009378664 | -0.023733946519 | 0 | 181 | 199.928696 | 37.135391 | E26 | DROP |
| 1.45 | T6 | PE6 + S16 | 2.140535334856 | -0.025207990328 | 0 | 2 | 198.059082 | 36.880204 | E27 | DROP |
| 1.46 | T6 | PE3 + S16 | 2.140275953268 | -0.025467371915 | 0 | 0 | 198.046600 | 35.260772 | E28 | DROP |
| 1.47 | T6 | PE3 + S8 | 2.141195685477 | -0.024547639706 | 0 | 0 | 201.377502 | 40.493629 | E29 | DROP |
| 1.48 | T6 | PE6 + S8 | 2.139885491522 | -0.025857833662 | 0 | 3 | 200.877380 | 42.693466 | E30 | DROP |
| 1.49 | T6 | PE6 + S4 | 2.141682658685 | -0.024060666498 | 0 | 2 | 202.196716 | 37.452833 | E31 | DROP |
| 1.50 | T6 | PE3 + S4 | 2.142149589874 | -0.023593735309 | 0 | 2 | 202.875397 | 34.109762 | E32 | DROP |
| 1.51 | T6 | S8 | 2.141932324079 | -0.023811001105 | 0 | 0 | 201.387527 | 37.076721 | E33 | DROP |
| 1.52 | T6 | PE6 + N8 | 2.140231328004 | -0.025511997179 | 0 | 1 | 200.245331 | 36.365732 | E34 | DROP |
| 1.53 | T6 | PE6 + R8 | 2.138972234063 | -0.026771091120 | 0 | 2 | 200.798279 | 36.633275 | E35 | DROP |
| 1.54 | T6 | PE3 + S8 + XSA | 2.141697459143 | -0.024045866040 | 0 | 4 | 203.470673 | 34.939273 | E36 | DROP |
| 1.55 | T6 | PE6 + S8 + XSA | 2.142407866501 | -0.023335458682 | 0 | 0 | 202.880798 | 36.950402 | E37 | DROP |
| 1.56 | T6 | PE3 + S16 + XSA | 2.138200860274 | -0.027542464909 | 0 | 0 | 203.399811 | 35.075803 | E38 | DROP |
| 1.57 | T6 | PE6 + S16 + XSA | 2.138603825301 | -0.027139499882 | 0 | 0 | 202.379303 | 39.943269 | E39 | DROP |
| 1.58 | T6 | PE3 + S32 + XSA | 2.142530336894 | -0.023212988289 | 0 | 4 | 203.753525 | 34.909693 | E40 | DROP |
| 1.59 | T6 | PE6 + S32 + XSA | 2.142742425496 | -0.023000899687 | 0 | 2 | 203.885040 | 36.838456 | E41 | DROP |
| 1.60 | T6 | PE3 + S64 + XSA | 2.143687564997 | -0.022055760186 | 0 | 3 | 205.073242 | 35.164961 | E42 | DROP |
| 1.61 | T6 | PE6 + S64 + XSA | 2.144493604340 | -0.021249720843 | 0 | 2 | 205.480408 | 37.729557 | E43 | DROP |
| 1.62 | T6 | PE6 + S128 + XSA | 2.147375520813 | -0.018367804371 | 0 | 17 | 206.208984 | 38.039886 | E44 | DROP |
| 1.63 | T6 | S8 + XSA | 2.149530409904 | -0.016212915279 | 0 | 0 | 204.111191 | 38.184010 | E45 | DROP |
| 1.64 | T6 | B3 | 2.165743325183 | +0.000000000000 | 0 | 26 | 205.112839 | 40.412092 | E00 | Control |
| 1.65 | T7 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 41.734635 | E10 | Control |
| 1.66 | T7 | 12.5% zero + single split | 2.169170534008 | +0.003427208825 | 1407 | 1472 | 203.528534 | 39.301347 | E46 | DROP |
| 1.67 | T6 | R32 | 2.146503560249 | -0.019239764934 | 0 | 36 | 200.833267 | 40.798415 | E85 | Ablation |
| 1.68 | T6 | PE3 + R32 | 2.140220173413 | -0.025523151770 | 0 | 55 | 199.374680 | 37.042359 | E86 | KEEP |
| 1.69 | T8 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 41.342966 | E10 | Control |
| 1.70 | T8 | 12.5% zero + guarded split | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 66.051787 | E10 | DROP |
| 1.71 | T4 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 45.115228 | E10 | Control |
| 1.72 | T4 | 12.5% zero + step 64 split | 2.171933461104 | +0.006190135920 | 0 | 148 | 204.517029 | 46.873888 | E87 | DROP |
| 1.73 | T8 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 41.520296 | E10 | Control |
| 1.74 | T8 | 12.5% zero + guarded step 64 split | 2.169345434992 | +0.003602109809 | 1404 | 1560 | 204.215698 | 44.720756 | E88 | DROP |
| 1.75 | T4 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 47.544411 | E10 | Control |
| 1.76 | T4 | 12.5% zero + step 32 split | 2.171948853870 | +0.006205528687 | 0 | 217 | 205.805664 | 43.333664 | E89 | DROP |
| 1.77 | T4 | 12.5% zero | 2.169075798278 | +0.003332473095 | 1410 | 1570 | 204.053131 | 51.658049 | E10 | Control |
| 1.78 | T4 | 12.5% zero + step 16 split | 2.171330717153 | +0.005587391970 | 11 | 409 | 206.331573 | 52.507497 | E90 | DROP |

</details>

<details>
<summary>All 40 seed-42 selection runs at 1,024 updates</summary>

| Run | Build | Recipe | BPB | Δ B3 | Dormant | Below 25% | ‖logits‖₂ | Wall s | Export | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2.01 | T6 | B3 | 2.000864878336 | +0.000000000000 | 0 | 29 | 212.216507 | 79.657260 | E47 | Control |
| 2.02 | T6 | PE3 + S16 | 1.981660110405 | -0.019204767930 | 0 | 99 | 208.547852 | 80.214844 | E48 | DROP |
| 2.03 | T6 | PE3 + S16 + XSA | 1.980598639313 | -0.020266239023 | 0 | 1 | 211.641739 | 77.352333 | E49 | DROP |
| 2.04 | T6 | PE6 + S8 | 1.982425473794 | -0.018439404542 | 0 | 30 | 211.781830 | 81.474565 | E50 | DROP |
| 2.05 | T6 | PE6 + S16 + XSA | 1.981174070240 | -0.019690808095 | 0 | 1 | 211.732574 | 81.597432 | E51 | DROP |
| 2.06 | T6 | PE3 | 1.988610416775 | -0.012254461561 | 596 | 1632 | 209.812210 | 80.042647 | E52 | DROP (spike) |
| 2.07 | T6 | PE6 | 1.985952126170 | -0.014912752166 | 0 | 119 | 209.704178 | 82.652178 | E53 | KEEP |
| 2.08 | T6 | S16 | 1.985512130687 | -0.015352747649 | 0 | 1 | 209.947723 | 78.467067 | E54 | DROP |
| 2.09 | T6 | PE3 + N16 + XSA | 1.981179537744 | -0.019685340591 | 0 | 0 | 211.684357 | 67.987599 | E55 | DROP |
| 2.10 | T6 | PE3 + R16 + XSA | 1.977388428743 | -0.023476449593 | 0 | 1 | 211.268845 | 69.179050 | E56 | DROP |
| 2.11 | T6 | S16 + XSA | 1.988625229795 | -0.012239648540 | 0 | 0 | 212.682343 | 76.917511 | E57 | DROP |
| 2.12 | T6 | PE3 + S8 | 1.984295405389 | -0.016569472947 | 0 | 14 | 211.594635 | 68.196776 | E58 | DROP |
| 2.13 | T6 | PE3 + N8 | 1.982802150144 | -0.018062728192 | 0 | 10 | 211.808533 | 67.660693 | E59 | DROP |
| 2.14 | T6 | PE3 + R8 | 1.978012809369 | -0.022852068966 | 0 | 18 | 211.919403 | 68.227637 | E60 | DROP |
| 2.15 | T6 | PE6 + N8 | 1.981483072575 | -0.019381805761 | 0 | 34 | 212.121628 | 72.273591 | E61 | DROP |
| 2.16 | T6 | PE6 + R8 | 1.977267003019 | -0.023597875317 | 0 | 12 | 211.612091 | 72.190830 | E62 | DROP |
| 2.17 | T6 | S8 | 1.986355349147 | -0.014509529189 | 0 | 6 | 211.104980 | 74.681088 | E63 | DROP |
| 2.18 | T6 | PE3 + N16 | 1.980888397353 | -0.019976480982 | 0 | 186 | 208.397614 | 68.478105 | E64 | DROP |
| 2.19 | T6 | PE3 + R16 | 1.978136248289 | -0.022728630046 | 0 | 13 | 210.266800 | 68.702780 | E65 | DROP |
| 2.20 | T6 | PE6 + S16 | 1.982119000651 | -0.018745877685 | 16 | 371 | 208.469467 | 72.141374 | E66 | DROP |
| 2.21 | T6 | PE6 + N16 | 1.981407466327 | -0.019457412008 | 0 | 142 | 208.476135 | 72.165631 | E67 | DROP |
| 2.22 | T6 | PE6 + R16 | 1.979436713395 | -0.021428164941 | 0 | 25 | 209.605576 | 72.394458 | E68 | DROP |
| 2.23 | T6 | PE3 + S32 | 1.980116892793 | -0.020747985542 | 44 | 402 | 209.969604 | 68.472508 | E69 | DROP |
| 2.24 | T6 | PE3 + S64 | 1.983416337294 | -0.017448541042 | 227 | 959 | 209.679489 | 69.073948 | E70 | DROP |
| 2.25 | T6 | B3 | 2.000864878336 | +0.000000000000 | 0 | 29 | 212.216507 | 79.306812 | E47 | Control |
| 2.26 | T6 | XSA | 2.020090592902 | +0.019225714566 | 0 | 19 | 214.481384 | 77.955433 | E71 | DROP |
| 2.27 | T6 | R16 | 1.982590679131 | -0.018274199205 | 0 | 22 | 209.960220 | 74.841630 | E72 | DROP |
| 2.28 | T6 | PE3 + N32 | 1.979370015989 | -0.021494862346 | 47 | 537 | 208.973984 | 68.707912 | E73 | DROP |
| 2.29 | T6 | PE3 + N64 | 1.983920706215 | -0.016944172120 | 140 | 816 | 209.356537 | 68.548624 | E74 | DROP |
| 2.30 | T6 | PE3 + R32 | 1.976533436117 | -0.024331442218 | 1 | 141 | 208.946854 | 72.020606 | E75 | KEEP |
| 2.31 | T6 | PE3 + R64 | 1.981176776237 | -0.019688102098 | 430 | 1449 | 209.570602 | 73.079731 | E76 | DROP |
| 2.32 | T6 | PE6 + N32 | 1.977748867016 | -0.023116011319 | 33 | 410 | 209.897552 | 75.033836 | E77 | DROP |
| 2.33 | T6 | PE6 + N64 | 1.983434021876 | -0.017430856460 | 0 | 111 | 209.330643 | 75.467079 | E78 | DROP |
| 2.34 | T6 | PE6 + R32 | 1.977142126579 | -0.023722751756 | 21 | 486 | 208.895218 | 75.092868 | E79 | DROP |
| 2.35 | T6 | PE6 + R64 | 1.981097252094 | -0.019767626242 | 102 | 740 | 209.333099 | 75.210320 | E80 | DROP |
| 2.36 | T6 | PE6 + S32 | 1.979804169788 | -0.021060708548 | 213 | 950 | 209.290588 | 75.360735 | E81 | DROP |
| 2.37 | T6 | PE6 + S64 | 1.984722323673 | -0.016142554662 | 401 | 1442 | 209.809998 | 76.025380 | E82 | DROP |
| 2.38 | T6 | R32 | 1.985910028886 | -0.014954849450 | 0 | 28 | 210.670822 | 77.127883 | E83 | Ablation |
| 2.39 | T6 | PE3 + R32 + XSA | 1.980584233571 | -0.020280644764 | 0 | 2 | 212.917145 | 75.053110 | E84 | DROP |
| 2.40 | T9 | B3 at main | 2.000864878336 | +0.000000000000 | 0 | 29 | 212.216507 | 77.803151 | E47 | Control |

</details>

<details>
<summary>All zero-shot selection comparisons on matched targets</summary>

| Export | Steps | Recipe | 512 | 2,048 | 4,096 | 4,096 − 512 | Δ B3 at 4,096 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| E00 | 512 | B3 at main | 2.272759536966 | 2.276318674804 | 2.280567246452 | +0.007807709486 | +0.000000000000 |
| E05 | 512 | XSA | 2.282880944463 | 2.285935709965 | 2.288709946149 | +0.005829001686 | +0.008142699697 |
| E06 | 512 | S128 | 2.266907674281 | 2.264406303172 | 2.264524902411 | -0.002382771870 | -0.016042344041 |
| E06 | 512 | S128 scale off at test | 2.266910456387 | 2.264363903578 | 2.264404662494 | -0.002505793893 | -0.016162583958 |
| E07 | 512 | S256 | 2.273728523341 | 2.271168392277 | 2.271177626492 | -0.002550896849 | -0.009389619960 |
| E07 | 512 | S256 scale off at test | 2.273728523341 | 2.271215300281 | 2.271236174197 | -0.002492349144 | -0.009331072255 |
| E08 | 512 | S512 | 2.277854963056 | 2.275668622133 | 2.275642853415 | -0.002212109641 | -0.004924393037 |
| E08 | 512 | S512 scale off at test | 2.277854963056 | 2.275690020474 | 2.275682958274 | -0.002172004781 | -0.004884288178 |
| E09 | 512 | S128 + XSA | 2.268662489691 | 2.266910308261 | 2.266938584423 | -0.001723905268 | -0.013628662029 |
| E01 | 512 | PE3 | 2.263931327373 | 2.267984425897 | 2.273681695878 | +0.009750368505 | -0.006885550574 |
| E02 | 512 | PE6 | 2.262954170923 | 2.266189595159 | 2.271541006346 | +0.008586835423 | -0.009026240106 |
| E13 | 512 | R128 | 2.267875951975 | 2.265745220971 | 2.266037481348 | -0.001838470627 | -0.014529765104 |
| E14 | 512 | N128 | 2.267274901547 | 2.264914884689 | 2.264946771563 | -0.002328129984 | -0.015620474889 |
| E15 | 512 | PE3 + S128 | 2.257444152467 | 2.254733373447 | 2.254827802142 | -0.002616350324 | -0.025739444310 |
| E16 | 512 | PE6 + S128 | 2.259142519279 | 2.256215640217 | 2.256484191655 | -0.002658327624 | -0.024083054797 |
| E17 | 512 | PE3 + N128 | 2.258548847279 | 2.255501135362 | 2.255516362358 | -0.003032484921 | -0.025050884094 |
| E18 | 512 | PE6 + N128 | 2.259355975511 | 2.255923440474 | 2.256004767230 | -0.003351208280 | -0.024562479222 |
| E19 | 512 | PE3 + R128 | 2.258832680259 | 2.256260326760 | 2.256613762799 | -0.002218917461 | -0.023953483653 |
| E20 | 512 | S64 | 2.258557505732 | 2.256368323763 | 2.256475251016 | -0.002082254716 | -0.024091995436 |
| E21 | 512 | PE3 + S64 | 2.254527410403 | 2.251501745448 | 2.251561204231 | -0.002966206172 | -0.029006042221 |
| E22 | 512 | PE6 + S64 | 2.254688020584 | 2.251681615104 | 2.251778835873 | -0.002909184711 | -0.028788410579 |
| E23 | 512 | PE3 + S256 | 2.265589344791 | 2.262101823538 | 2.262132298213 | -0.003457046578 | -0.018434948239 |
| E24 | 512 | PE3 + S128 + XSA | 2.257320604838 | 2.254547206113 | 2.254443632990 | -0.002876971848 | -0.026123613462 |
| E08 | 512 | S2048 | 2.277854963056 | 2.279893352238 | 2.280610989929 | +0.002756026873 | +0.000043743477 |
| E25 | 512 | PE3 + S32 | 2.251777729278 | 2.249702478147 | 2.250032883599 | -0.001744845679 | -0.030534362853 |
| E26 | 512 | PE6 + S32 | 2.250710587282 | 2.248673544659 | 2.248981112144 | -0.001729475138 | -0.031586134308 |
| E27 | 512 | PE6 + S16 | 2.249780201651 | 2.247752535326 | 2.248269264681 | -0.001510936970 | -0.032297981771 |
| E28 | 512 | PE3 + S16 | 2.250135710536 | 2.247958775658 | 2.248412323645 | -0.001723386891 | -0.032154922807 |
| E29 | 512 | PE3 + S8 | 2.251226733197 | 2.249897013547 | 2.250133556532 | -0.001093176665 | -0.030433689920 |
| E30 | 512 | PE6 + S8 | 2.249447056109 | 2.248276879295 | 2.248648440964 | -0.000798615145 | -0.031918805488 |
| E31 | 512 | PE6 + S4 | 2.252488478489 | 2.252716747101 | 2.253977010012 | +0.001488531522 | -0.026590236440 |
| E32 | 512 | PE3 + S4 | 2.253419706615 | 2.253337332633 | 2.254622058138 | +0.001202351523 | -0.025945188314 |
| E33 | 512 | S8 | 2.252155517791 | 2.251536431462 | 2.252028264824 | -0.000127252967 | -0.028538981628 |
| E34 | 512 | PE6 + N8 | 2.249862886455 | 2.248717029876 | 2.248979417186 | -0.000883469269 | -0.031587829266 |
| E35 | 512 | PE6 + R8 | 2.247704089861 | 2.246977399946 | 2.248099005648 | +0.000394915787 | -0.032468240804 |
| E36 | 512 | PE3 + S8 + XSA | 2.251064433420 | 2.250113757781 | 2.250639435615 | -0.000424997806 | -0.029927810837 |
| E37 | 512 | PE6 + S8 + XSA | 2.253074131942 | 2.252152854341 | 2.252631738107 | -0.000442393835 | -0.027935508345 |
| E38 | 512 | PE3 + S16 + XSA | 2.249459583796 | 2.247833743679 | 2.248109426313 | -0.001350157483 | -0.032457820139 |
| E39 | 512 | PE6 + S16 + XSA | 2.249879366293 | 2.248294942218 | 2.248478005229 | -0.001401361064 | -0.032089241223 |
| E40 | 512 | PE3 + S32 + XSA | 2.251034770654 | 2.248807092338 | 2.249138036631 | -0.001896734023 | -0.031429209821 |
| E41 | 512 | PE6 + S32 + XSA | 2.252383280488 | 2.250372941689 | 2.250647974558 | -0.001735305930 | -0.029919271894 |
| E42 | 512 | PE3 + S64 + XSA | 2.253045213366 | 2.250304640888 | 2.250267433018 | -0.002777780348 | -0.030299813434 |
| E43 | 512 | PE6 + S64 + XSA | 2.252770611476 | 2.250072586391 | 2.250094483110 | -0.002676128366 | -0.030472763342 |
| E44 | 512 | PE6 + S128 + XSA | 2.256494951882 | 2.253681038781 | 2.253617297554 | -0.002877654328 | -0.026949948898 |
| E45 | 512 | S8 + XSA | 2.259383322466 | 2.258627179427 | 2.259385334106 | +0.000002011640 | -0.021181912346 |
| E47 | 1024 | B3 | 2.113277616111 | 2.119318223554 | 2.129254879412 | +0.015977263301 | +0.000000000000 |
| E48 | 1024 | PE3 + S16 | 2.096607395691 | 2.094553824298 | 2.095652923192 | -0.000954472499 | -0.033601956220 |
| E48 | 1024 | PE3 + S16 scale off at test | 2.096514137894 | 2.093941863518 | 2.094579201801 | -0.001934936093 | -0.034675677611 |
| E49 | 1024 | PE3 + S16 + XSA | 2.094167269764 | 2.092072476341 | 2.093183416349 | -0.000983853415 | -0.036071463062 |
| E49 | 1024 | PE3 + S16 + XSA scale off at test | 2.094507384766 | 2.092086023912 | 2.092798545072 | -0.001708839694 | -0.036456334339 |
| E50 | 1024 | PE6 + S8 | 2.095881885111 | 2.094317416484 | 2.095286502739 | -0.000595382372 | -0.033968376672 |
| E50 | 1024 | PE6 + S8 scale off at test | 2.096344003570 | 2.094578824969 | 2.095324081788 | -0.001019921782 | -0.033930797624 |
| E51 | 1024 | PE6 + S16 + XSA | 2.095817166687 | 2.093134378721 | 2.094118365317 | -0.001698801370 | -0.035136514095 |
| E51 | 1024 | PE6 + S16 + XSA scale off at test | 2.096288556080 | 2.093569990814 | 2.094200346204 | -0.002088209876 | -0.035054533208 |
| E52 | 1024 | PE3 | 2.103639615468 | 2.143094075869 | 2.154251746793 | +0.050612131325 | +0.024996867382 |
| E53 | 1024 | PE6 | 2.099320144128 | 2.108197789125 | 2.120369209222 | +0.021049065095 | -0.008885670189 |
| E54 | 1024 | S16 | 2.096976330974 | 2.095241979712 | 2.096057305593 | -0.000919025381 | -0.033197573819 |
| E54 | 1024 | S16 scale off at test | 2.097134139152 | 2.095052259959 | 2.095559404419 | -0.001574734733 | -0.033695474993 |
| E55 | 1024 | PE3 + N16 + XSA | 2.096383290492 | 2.093884856206 | 2.094473762518 | -0.001909527974 | -0.034781116894 |
| E56 | 1024 | PE3 + R16 + XSA | 2.092696008995 | 2.091208072895 | 2.093037465327 | +0.000341456332 | -0.036217414085 |
| E57 | 1024 | S16 + XSA | 2.101713291423 | 2.099114198759 | 2.100208805052 | -0.001504486372 | -0.029046074360 |
| E57 | 1024 | S16 + XSA scale off at test | 2.101980423992 | 2.099370003964 | 2.100024508583 | -0.001955915409 | -0.029230370828 |
| E58 | 1024 | PE3 + S8 | 2.097178456751 | 2.096280223369 | 2.097335092614 | +0.000156635863 | -0.031919786797 |
| E58 | 1024 | PE3 + S8 scale off at test | 2.097464491622 | 2.096090044288 | 2.096655344428 | -0.000809147194 | -0.032599534983 |
| E59 | 1024 | PE3 + N8 | 2.094720526483 | 2.092970918291 | 2.093698093425 | -0.001022433058 | -0.035556785986 |
| E60 | 1024 | PE3 + R8 | 2.091089753013 | 2.089652419922 | 2.092049421537 | +0.000959668524 | -0.037205457875 |
| E61 | 1024 | PE6 + N8 | 2.095530084339 | 2.093349559183 | 2.094075038467 | -0.001455045872 | -0.035179840945 |
| E62 | 1024 | PE6 + R8 | 2.090916089381 | 2.088957572055 | 2.091474642468 | +0.000558553087 | -0.037780236943 |
| E63 | 1024 | S8 | 2.098181207838 | 2.096581968737 | 2.097743281972 | -0.000437925866 | -0.031511597440 |
| E63 | 1024 | S8 scale off at test | 2.098362057168 | 2.096662148353 | 2.097438117154 | -0.000923940015 | -0.031816762258 |
| E64 | 1024 | PE3 + N16 | 2.095029796919 | 2.092655602966 | 2.093247130061 | -0.001782666858 | -0.036007749351 |
| E65 | 1024 | PE3 + R16 | 2.092977028671 | 2.090432427728 | 2.092128737295 | -0.000848291376 | -0.037126142117 |
| E66 | 1024 | PE6 + S16 | 2.096658365465 | 2.094638903761 | 2.095653769009 | -0.001004596456 | -0.033601110402 |
| E66 | 1024 | PE6 + S16 scale off at test | 2.096604468520 | 2.094101763471 | 2.094600583341 | -0.002003885179 | -0.034654296070 |
| E67 | 1024 | PE6 + N16 | 2.096400864548 | 2.093211906973 | 2.094048007893 | -0.002352856655 | -0.035206871519 |
| E68 | 1024 | PE6 + R16 | 2.094604022698 | 2.092458417343 | 2.094135241805 | -0.000468780893 | -0.035119637607 |
| E69 | 1024 | PE3 + S32 | 2.093086684240 | 2.089576381022 | 2.090417121395 | -0.002669562844 | -0.038837758016 |
| E69 | 1024 | PE3 + S32 scale off at test | 2.093221199299 | 2.089508138539 | 2.090103426334 | -0.003117772966 | -0.039151453078 |
| E70 | 1024 | PE3 + S64 | 2.098391596480 | 2.094744850529 | 2.095383585089 | -0.003008011391 | -0.033871294322 |
| E70 | 1024 | PE3 + S64 scale off at test | 2.098325904884 | 2.094190542087 | 2.094464981612 | -0.003860923271 | -0.034789897799 |
| E71 | 1024 | XSA | 2.134133433996 | 2.140065133626 | 2.148105395609 | +0.013971961613 | +0.018850516198 |
| E72 | 1024 | R16 | 2.096736970533 | 2.094512194143 | 2.096050568488 | -0.000686402044 | -0.033204310923 |
| E73 | 1024 | PE3 + N32 | 2.093002567606 | 2.089166083008 | 2.089780260046 | -0.003222307560 | -0.039474619366 |
| E74 | 1024 | PE3 + N64 | 2.098805094480 | 2.094511300746 | 2.094886883607 | -0.003918210873 | -0.034367995805 |
| E75 | 1024 | PE3 + R32 | 2.091361281087 | 2.088072797724 | 2.089302871069 | -0.002058410018 | -0.039952008343 |
| E76 | 1024 | PE3 + R64 | 2.095655995660 | 2.092528880171 | 2.093444390217 | -0.002211605443 | -0.035810489195 |
| E77 | 1024 | PE6 + N32 | 2.094061250562 | 2.090464738273 | 2.091257779786 | -0.002803470776 | -0.037997099626 |
| E78 | 1024 | PE6 + N64 | 2.097131856568 | 2.093291116769 | 2.093595479676 | -0.003536376892 | -0.035659399736 |
| E79 | 1024 | PE6 + R32 | 2.091580179888 | 2.088775853939 | 2.090156063758 | -0.001424116130 | -0.039098815653 |
| E80 | 1024 | PE6 + R64 | 2.094470403124 | 2.091461745991 | 2.092662827008 | -0.001807576116 | -0.036592052404 |
| E81 | 1024 | PE6 + S32 | 2.093115949862 | 2.089751552160 | 2.090901173646 | -0.002214776216 | -0.038353705766 |
| E81 | 1024 | PE6 + S32 scale off at test | 2.093217453140 | 2.089408027904 | 2.090091246635 | -0.003126206504 | -0.039163632776 |
| E82 | 1024 | PE6 + S64 | 2.098473211362 | 2.094440412345 | 2.095170318377 | -0.003302892985 | -0.034084561035 |
| E82 | 1024 | PE6 + S64 scale off at test | 2.098420035821 | 2.093976207768 | 2.094421489469 | -0.003998546352 | -0.034833389943 |
| E83 | 1024 | R32 | 2.098677091531 | 2.095742274681 | 2.096801947636 | -0.001875143895 | -0.032452931776 |
| E84 | 1024 | PE3 + R32 + XSA | 2.095406055402 | 2.093397155261 | 2.094774661486 | -0.000631393916 | -0.034480217926 |
| E85 | 512 | R32 | 2.252670105188 | 2.250791283814 | 2.251042895538 | -0.001627209650 | -0.029524350914 |
| E86 | 512 | PE3 + R32 | 2.249030964668 | 2.246262286638 | 2.246743114212 | -0.002287850456 | -0.033824132240 |

</details>

<details>
<summary>SHA-256 receipts for all screening builds and exports</summary>

Each export digest covers the entire FP32 `model.safetensors`. Identical
files share a receipt even when the configuration or binary differs.

| Build | Description | AOT executable SHA-256 |
| --- | --- | --- |
| T0 | Initial B3 | `3b8ad85836d1c586f3a0c8e4d13f2cf4cd3738f18d6ce9f941f99b0c5fa9ed96` |
| T1 | Absolute guard | `5937a6bd379fb996a0dcc2cf23d084a7b38d5edbd8ab10e40179edb1d06239fa` |
| T2 | Per-head and MuonH | `4a588c9f7128f7226e2fec09755cc2105396c2843be86baf19b3b169cdb1241e` |
| T3 | Attention | `a00112d0605c5583febdda96d7494d449ea8451a35cd75df12898a3e45f83684` |
| T4 | Batched heads and revival | `8b83441ddb5300fc2f533dc59fe78c3f807c794465773069e1b316db815be6a9` |
| T5 | DS-mHC | `85baa298fa2041a9fcd28070dbc36ea611cd2c6266435e9e8f6896c04d94ba7b` |
| T6 | Factorial grid | `043fa9ba295a4ed683706555a95370184e776a3cf8bab566cdda1cf25911d3e6` |
| T7 | Single split | `c5e126bb0d04a603e78f7a0d12012597dbbc2d337b7d22c2370045ec8ff209d0` |
| T8 | Guarded split | `8a13aba5707581b58f1b194adbd4c4a5253013316984aa348eaf76d98717d174` |
| T9 | Rebuilt 5410396 | `c46949a1ad6d8b2c6462cea5f037e7f8eae8ed9a6f653a15da91b3cddf105d91` |

| Export | Weights SHA-256 |
| --- | --- |
| E00 | `d535b854710e4ace34adf526d57a177c6b54ab70783f4b6ee2f1fab04d5f79e5` |
| E01 | `0be80a6867b382a3e422742b6e3e503eb53cfcb9e5f0c9c3fd8f33365b409db4` |
| E02 | `8004c9824a2be62450fde6b99d69aeab1dd40f4c187d8b29f5314a7bda38d404` |
| E03 | `d29c3b9c74b26d2bbeee4b7bc0799ff0d9e7496befd45a65acfb61c8e06fb61f` |
| E04 | `e49ac11b3dba3e1057f5a921cff5cb755cf07e61856ac8a3198dca05c16f4498` |
| E05 | `74403b48b56353ed8c897d63e8653832d14700ebd319fe2981844f7c0331e7fc` |
| E06 | `7cc9bd982df9190d5ba75131cb7bb76c30a6c93a1ff4c627985a577d23839df1` |
| E07 | `5204dc373cefe482f4a387a2d4cab28e50186c80c6a73696a05daf1b9a57a08e` |
| E08 | `dad86b3bda1b037e6be0c971cdb86cee50f05abe6cfcc013d34f780df5ab6138` |
| E09 | `992a5077b8cb908946bc9ef11c865132cfb2c78de3744ae95c1e5967dd48ac65` |
| E10 | `9711d9458157ba6a3f6496a9641dadeaf8eabdf7f2e02d87b1625bd28a1ead66` |
| E11 | `b892753e2dc61be9b1742e4d7facb0c3a9f9ceb8c4262ce4f953aa3fc08407e7` |
| E12 | `735f437cae9a7a5bca6034485a3de8c3826d3345d9f50c4ed266a2af5c8d60a1` |
| E13 | `57cfaa69a60e9ebb417602759750392fbf4af1d020d58580d5240cea0f0d6592` |
| E14 | `1ac134518e760d501c5ea8ed4c0c419cf8840c296e93e087586b702d72a40844` |
| E15 | `056e842cfd52077823f5fca7b24ffb242eed45c938793d5610cb9865edcd37c6` |
| E16 | `2b1213d731a7ca1714c20fcb5444c6d50b359cf0e23433aa1308bf7c7efba8bd` |
| E17 | `ade0e1533e51afb462e1135dd16cc837362988ca7a6508338cd0279f5caa3308` |
| E18 | `9661465b242aa914c38ce4e656b11d09da5ffd8ad203166c4d7c282b2eb0ecd7` |
| E19 | `76cd574c27e793805a59cfe978fe480257ec64220cc32a40ae99a3f9d3a913a7` |
| E20 | `d54aaabda1f6b8dc3587429b6d5eeeca3ea527053afd4c8ae2940b046824c211` |
| E21 | `52de281308bd3605b2b5ea6bb345f96f1f4dcceae068a5be918a439926a6ccd2` |
| E22 | `91c11e36177b34b3c13ffc6926ba1aee1504b3a8715ba695f03ef181ec90f641` |
| E23 | `bc976a48079d4d0ef5b9d1f4be3b37444a2cd073710aa622428e86161c7754bc` |
| E24 | `581c21b9daf9cc1a7c6224315f2a1bf1889be9b0e08b697671b13e21af43bcf8` |
| E25 | `e3ac1fa334d1d9505c6196d0b36fe45979b5d59768dfcaa9730d2b3337113d22` |
| E26 | `ea746306ff0be509cd255cc6a3b0ff5921c80197b384e691b813fa9d77665513` |
| E27 | `173850f7a7f652a7a0058f0f3ac27f64722b6b321616acc178883b9955760330` |
| E28 | `e9b6ef44450fa80300a3224a46c724bb3fb9ad53794ee2aa40ed818a3e2a0cca` |
| E29 | `77c1bf5a0d54646282e36219c27cb5598dc054002b97acbe64a6166b6d00cfa1` |
| E30 | `1654238f8209d3bd804aefdcc6a10d8d05ee5392cc3c3c99e4658ba0d1ecca7f` |
| E31 | `97b6402aabb33f93bad0110e69c1fa9c8efcee525cbf29ae53be4bee7d4391d0` |
| E32 | `49143d31079703ac5e00525fdd4810fee0ab93add39c18d44e752f356d5b8dc6` |
| E33 | `73d9d3a48f580d719e48f5f78d0191a5abea3a4d84597471a28dbd430d912d18` |
| E34 | `6e5d13e07a387d2eb00027f19a20516dab4de7e8adf4fa677a7583ba177a10c0` |
| E35 | `3e900706100481bf7e30c0170dcb4710bfe6256e0cc4f3acc6f60594fb03d2b3` |
| E36 | `e77d275c6fb5a35714cdb79a669231cfb31c163ee30dfea13bbba5255e19df95` |
| E37 | `a8557f839fd7e537195a661c6729182e5f5706521b61df45db4d83192ea80924` |
| E38 | `b1bf6dc4d6b97d16aac0b4c9d6c4ff592be5141dfdc258a46205b87372d779a0` |
| E39 | `941fef7c47389ee108a761b903048145d447de3aa45b3cae3a8de526249ace43` |
| E40 | `404641e571f3ab5fea1173442df451beeda289c7fb794670135c951078b6ed1c` |
| E41 | `e9cfaf07d378340fbc5a42b73e46fe4aa08543beba9b25079f0fc77b372b4efd` |
| E42 | `dd4ac250b7bec0df4a457acdf1b7b8fcb5dd4f12f42415b2be7ae5fc814fc9cd` |
| E43 | `0091003735ebd5045e180298e5b1a0ce633d0971cfa811926b8ff5473b9405ba` |
| E44 | `4d1612ed40edf99dc9d3fa203ee8f3af72a26ec03997937e20fa06b52fa53b4c` |
| E45 | `74c2ba99c30952b2e3ea43bf9baa555dc3dad12327fbe1cf336671ca45b50965` |
| E46 | `14b1701d864965f29840671facc0ce81cf16bb14c8f2be7a664f22fa50f4d2bd` |
| E47 | `2573298bf610536ff56ac4f8002fa0546fed31acf130f347df97a9fb325d9b21` |
| E48 | `03bd6acb3befe3a5b8e92af42f4e4e760f2dac1a320f90f008339f0eecb86ec9` |
| E49 | `94887476997dfc6fafbd1d85e7731a2d5fe6d7b6a58a4b1f1203794edbd65c27` |
| E50 | `7d8ac4820efb807f58f76441e41c314d384eac9e0af7420380b14bf08a6d3e6e` |
| E51 | `dff54ef6243c42605e6f958d87789c0d26e5b66c0d88866708732bce35789eef` |
| E52 | `b7080470c2178ad0cbf8a177f2b29fafe1c494b87950425cb1ba2cc00589dd6d` |
| E53 | `748a6cb435f07face2150458dc192b0fbe95cc334fdd0163b7321ea7cd9372f0` |
| E54 | `3973aae8119c3a225506d9b95c33f37a65046101b8c78c5384d5cb5c94ee45ce` |
| E55 | `fdc1f427e6ca68fbacd76c94d49912187915526f37558f13d806cebb4a9835de` |
| E56 | `b34e0d6e2ea618a9854f227b517577c12953e172f3d38f890d6c9ecbc761ac70` |
| E57 | `c73038035c0b7ad3d41d88b102131f0824e67dd3c0dc13d7059611a1199069ef` |
| E58 | `5b8aa8e7682b22f2aff70e115cd0e52eeadf8fcf8d5883c18f92f1fc9cb72169` |
| E59 | `8cc7c31505d7ca823131ac36a0260bfc7ca3679011f0f9d7d5fbf5f5dafc6e2e` |
| E60 | `4a51bcffce7876dc5c945c2537830aee20f731a0d9fff509c53077faafd3ca85` |
| E61 | `df2519dd883f6aa05eab12182f3bb1e86e7f7f51efc518aa3010bc4e0785787f` |
| E62 | `89e91dfc21fed65ec0bf8b846099771925f79f6d971c6f5b6dae1b8265c23fe4` |
| E63 | `dc7fffe2e790ab9ac9c098b763e0add3a47498facad50dd5b4600e398fc90a1d` |
| E64 | `dd095fec271724defcb35a5b3b9f05d63bde6e408e53241ae314e15976d12136` |
| E65 | `46e33929068046e1e754c4a4d01c78909b78270cde82d04af221b2f27dda9ca1` |
| E66 | `c72f0facc648636fc4489ee7204f5d81187c16230a9f216305abd9b0eb615da8` |
| E67 | `c1aeebd3f8a50aba046e529dfc48f8ed336d79ec35120db72219bf7c66d1ce5c` |
| E68 | `63a3f6f7dfeeda83d704b7bb53ded1bce23e3071d602554c586d95936639ac82` |
| E69 | `dc7b19fe61ff65daafd1079939885c8b073b8cb77033149879924da811de771e` |
| E70 | `ecca3134fd57c6937ab4d53b00604d87acf9fa61b65d66784d5784007b2eeb8b` |
| E71 | `a797adb68f3a2df74beb4fdb703a5a87e4d3259e5bda26a568b0b1b7d12a70bb` |
| E72 | `c17a1868c87a66deacc1891c2d7b96d7a14d7053d4cce34e74f3d324667cc6f9` |
| E73 | `99342a71b3d5834aeeaab0066eb043d4dc32a892b1ebf297fcf62e0a005434fb` |
| E74 | `fb535d79a474ddfe9a3e1dc620299d2a3f5ed2ad2779fc8933466a375db23aa9` |
| E75 | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |
| E76 | `bec8d0e18d16866dc0019c60ee212cd03163dffb6aa656932cc0dcdd995fe01c` |
| E77 | `550d062b5aa6c2bfacc46a4ec918a4487cb8a69de8ddab8eecca05409d2b5ffc` |
| E78 | `b4942a28d010aee21105febcf06cf19b4ad2eca7c4f981eec067a2b1e25a37e1` |
| E79 | `6364a3ccc27653f50bb835ca0c4ea69a42f3866db7db59da6c4f69469c0da905` |
| E80 | `2d50dab070576cbc88ebbb447b1fb08c1888e94929eb9a64f32512dfbba020b3` |
| E81 | `c6357854a822441973e452786eb976e6c82add8f82436028b854258769f108d6` |
| E82 | `6eb7e6b07e112e4364ff037755dfef1f8bc3bed67980cb0c32e97c64a845ad1e` |
| E83 | `5fd1c40bc7b81c3b6d75dae6f1b28a51ce35a0bb9e5a699773308966f4d98bdf` |
| E84 | `9b11d8f56415e3f65e6f2932200ec0d469e1ef947210086f31be4de04d9a5d38` |
| E85 | `2023a0e28f44934793cc28f7ca2c0ad184385326ce58819858716b99129a0f37` |
| E86 | `7632ee10236606023be84b87bcdd27e95eced0650d9d2ab50b00001b6b7aaded` |
| E87 | `c8b6d5cb1107f301bc0c9173dbc8a45feccf37e430f00d786016a561a7a28259` |
| E88 | `ec059968778d5db81a9630f594a4c5bceef01f85a7deb83cf49c30b877b6dfae` |
| E89 | `bfcbac98cd9d9f640303456ff71009768cd7dc255d6de480498d0f0b4b22653a` |
| E90 | `e6f8169618fd1de74078beb683fd6cd5673622daa341eb8d85a94f218634d893` |

</details>

## MuonEq on M4 Max

**Keep MuonEq-C for hybrid PE3 as an opt-in quality improvement.**
At 1,024 updates it saved 0.007056 BPB on seed 42 and 0.008121 on
seed 1337 against the `0e0d52e` hybrid. Median wall time rose 2.30%
and 1.17% respectively. Both runs ended with zero dormant channels.
The all-global PE3 configuration still spiked with C.

### Held-out comparison

Seed 42 determined eligibility. Three hybrid variants beat 1.976533436117
BPB on selection. No all-global variant eliminated both dormancy and
spikes while matching PE3 on quality and speed. We locked the three
qualifiers and the hybrid control before confirmation. On seed 42 the
first pass ran champion, FFN R, C, RC. Seed 1337 used the reverse order.
The second pass reversed these orders and the third restored them.

All 24 runs completed without warnings. Repeats reproduced all 1,024
losses, gradient norms, learning rates, token counts and the exported
weights exactly. We then scored all 224 validation documents (218,130
labels, 961,928 bytes). Intervals use 10,000 paired document resamples
at a fixed seed. The two seeds give limited evidence about variation
across training runs.

| Seed | Hybrid PE3 | Validation BPB | Δ vs champion | Paired 95% interval | Dormant | Median s | Δ time |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 42 | Champion | 1.990469699809 | +0.000000000000 | — | 1 | 67.269165 | +0.00% |
| 42 | FFN R | 1.985413064461 | -0.005056635348 | [-0.006292, -0.003950] | 28 | 67.690251 | +0.63% |
| 42 | C | 1.983413822587 | -0.007055877221 | [-0.008303, -0.005910] | 0 | 68.814275 | +2.30% |
| 42 | RC | 1.986528117374 | -0.003941582434 | [-0.004977, -0.002922] | 0 | 69.321416 | +3.05% |
| 1337 | Champion | 1.999413575186 | +0.000000000000 | — | 0 | 67.674003 | +0.00% |
| 1337 | FFN R | 1.992820564747 | -0.006593010439 | [-0.007626, -0.005507] | 0 | 67.931206 | +0.38% |
| 1337 | C | 1.991292252418 | -0.008121322767 | [-0.009274, -0.007016] | 0 | 68.467477 | +1.17% |
| 1337 | RC | 1.991584431307 | -0.007829143879 | [-0.008786, -0.006817] | 64 | 68.774112 | +1.63% |

C had the lowest validation BPB on both seeds and beat RC on median
time. FFN R was slightly faster than C but had higher BPB on both seeds
and 28 dormant channels on seed 42. We dropped R, RC and FFN R to keep
one new option. Lower dormancy alone did not predict better BPB.

### Extrapolation to 4,096 tokens

Each pair of columns scores the same 512-token suffix with different
amounts of context. Only **two** validation documents were long enough.
The [108 reserved documents](#zero-shot-extrapolation-after-selection)
provide a larger check on the training shard outside training and
selection. The tokenizer had seen their text.

| Seed | Hybrid PE3 | Val 512 | Val 4,096 | Reserved 512 | Reserved 4,096 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Champion | 2.241802354215 | 2.237618627935 | 2.064193153374 | 2.062933001551 |
| 42 | FFN R | 2.233109336431 | 2.225109436811 | 2.060515036499 | 2.058877289055 |
| 42 | C | 2.235441936408 | 2.226275171226 | 2.057409658614 | 2.056250873970 |
| 42 | RC | 2.235922434938 | 2.230848064182 | 2.061763048613 | 2.060098274360 |
| 1337 | Champion | 2.244841164624 | 2.238392004444 | 2.072785848353 | 2.070520715256 |
| 1337 | FFN R | 2.240615620293 | 2.235525530686 | 2.065980455713 | 2.063743529761 |
| 1337 | C | 2.239107733920 | 2.230676679908 | 2.065566095100 | 2.063012427203 |
| 1337 | RC | 2.239673803663 | 2.232838591805 | 2.066422709473 | 2.064158896981 |

C beat the champion at 4,096 on both sets and both seeds. The two
validation documents are too few to establish a general long-context
advantage.

<details>
<summary>Confirmation times and unseen-seed exports</summary>

| Seed | Hybrid PE3 | Run 1 s | Run 2 s | Run 3 s |
| ---: | --- | ---: | ---: | ---: |
| 42 | Champion | 63.448490 | 67.269165 | 67.356718 |
| 42 | FFN R | 66.595461 | 67.690251 | 67.809698 |
| 42 | C | 69.107733 | 68.814275 | 68.482028 |
| 42 | RC | 70.183211 | 69.321416 | 68.789468 |
| 1337 | Champion | 74.793073 | 67.260128 | 67.674003 |
| 1337 | FFN R | 67.465506 | 68.004812 | 67.931206 |
| 1337 | C | 68.687750 | 68.377482 | 68.467477 |
| 1337 | RC | 69.948120 | 68.398288 | 68.774112 |

| Hybrid PE3 | Seed-1337 export SHA-256 |
| --- | --- |
| Champion | `b3b26e4700e675d989f28df2c27063b959f507443b6afc650b5d5a0ff93de4ac` |
| FFN R | `f60107c8072a059ee5ccad8a5c38821a230d6c72fe3741a2c724b4aba0c92f46` |
| C | `268c60b1ad09df72bc45f5fdbc5a472d72d6c31131d6175988cff5eb20d2a76a` |
| RC | `7deb85c0f766856e70823bdc45fc68d37b092cd395e1d69af4dcb31d4e91d38f` |

</details>

### Seed-42 selection

We repeated the [River-1 selection protocol](#selection-and-measurements)
at `0e0d52e` on the M4 Max. Each seed-42 run used the same 2,048 windows,
1,024 updates, 1,048,576 labels and one Metal submission per update.
Global layers attend to the full causal prefix. The hybrid uses three
32-token local layers per global layer with RoPE throughout. All runs
use matrix PE3 on the FFN. PE3 and PE6 in the table refer to attention.
Δ compares each row with plain PE3 in its own attention layout. Short
scores cover the 512 training-shard selection documents. The 4,096
column uses the 64 long selection documents and their fixed 512-token
suffixes. Wall seconds include training, checkpointing and export.
Each time is a single run and excludes scoring.

We tested [Chang et al., Algorithms 1–2 and Appendix J.3](https://arxiv.org/abs/2603.28254)
on the Nesterov direction just before Polar Express. R divides each output
row by `sqrt(sum(x²) + 1e-8)`. C does the same for each input column.
RC computes both divisors from the original direction. The paper specifies
a positive ε. We used the [authors’ GPU default](https://github.com/MaeChd/muon-eq/blob/99b6c8b8f6d8b7d3424e85606d76302a71a8ea79/llm-opt-baseline-gpu/llm-baselines/src/optim/muoneq.py#L128).
Only temporary storage changed. Persistent momentum, AdamW parameters,
the polar polynomial, gain, decay and schedule stayed fixed.

In stored `[out, in]` order, gate and up are 1,408 × 512 and down is
512 × 1,408. Each Q/K/V head owns 128 × 512 and each O head owns
512 × 128. The screening build swapped R and C when transposing O. The
retained C implementation scales O before transposition. Heads never
share reductions. FFN R leaves all attention updates unchanged.

| Recipe | Selection BPB | Δ BPB | 4,096 BPB | Wall s | Dormant | Norm at 793 | Peak (step) | Spikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global PE3 | 1.988610416775 | +0.000000000000 | 2.154251746793 | 68.003550 | 596 | 19.667458 | 19.667458 (793) | 1 |
| Global PE6 | 1.985952126170 | -0.002658290605 | 2.120369209222 | 76.627176 | 0 | 10.78634 | 10.78634 (793) | 0 |
| Global PE3 + R | 1.991748727685 | +0.003138310910 | 2.126684870320 | 70.024395 | 0 | 4.592339 | 10.654202 (16) | 0 |
| Global PE3 + RC | 1.988750274187 | +0.000139857412 | 2.126447956190 | 70.635348 | 0 | 9.244113 | 10.654883 (16) | 0 |
| Global PE3 + C | 1.982400439177 | -0.006209977598 | 2.121846533735 | 69.296922 | 17 | 15.687811 | 15.687811 (793) | 1 |
| Hybrid PE3 | 1.976533436117 | +0.000000000000 | 2.089302871069 | 65.863684 | 1 | 3.7633324 | 8.347106 (1) | 0 |
| Hybrid PE3 + R | 1.976985208437 | +0.000451772319 | 2.087793481142 | 68.911400 | 52 | 3.6931136 | 8.347106 (1) | 0 |
| Hybrid PE3 + RC | 1.974625908429 | -0.001907527688 | 2.085736313503 | 64.979756 | 0 | 3.614083 | 8.347106 (1) | 0 |
| Hybrid PE3 + C | 1.971644475629 | -0.004888960488 | 2.083452352499 | 64.567354 | 0 | 4.0063143 | 8.347106 (1) | 0 |
| Hybrid PE3 + FFN R | 1.971575655452 | -0.004957780665 | 2.083212039118 | 64.253427 | 28 | 3.0344357 | 8.347106 (1) | 0 |

Spikes count breaches of the rolling pre-clip gradient limit. Global
PE3 and global PE3 + C both failed at step 793 under the current guard.
The respective norms and limits were 19.667458 vs 11.0139265 and
15.687811 vs 11.058287. Their full-budget rows use the earlier screening
rule, which logged those spikes and retained the absolute ceiling of
1,000. The C replay matched every loss and gradient norm through step
792. The PE3 replay matched all 1,024 steps and the E52 export above.
All other trials kept the production guard.

R and RC removed both the spike and dormancy in global PE3. Both
took longer and neither improved short BPB. C improved global PE3 by
0.006210 BPB but still spiked. With hybrid attention, FFN R, C and RC
beat the champion and advanced to confirmation. FFN R led C by only
0.000069 BPB. Full R increased dormancy and missed the BPB target.

### Was global PE3 losing neurons?

On the [same 16,384-token probe](#dormancy-and-recovery), 391 channels
were already below 10% of their layer’s mean activity at the end of
[step 792](#numerical-checks-and-failure-handling). Of those, 180 were
still dormant at step 1,024 and 211 had recovered. Another 416 fell
below the threshold, giving 596 in total. The final counts in layers
5, 6 and 8 were 254, 245 and 97 respectively, with zero elsewhere.
No channel had exactly zero activity at either checkpoint. Dormancy
preceded the spike and changed membership over time. These two samples
cannot establish whether it caused the spike.

For each of 11,264 channels we inspected the gate row, up row and down
column. A channel counts as dead by weights if any of these three vectors
is identically zero. We also tested the smallest of their L2 norms and
the smallest of their maximum absolute weights against each cutoff.
All ten runs had **zero** dead channels and zero below each norm cutoff.
All had zero channels with activity below 1e-8, 1e-6 or 1e-4, measured
either directly or relative to the layer mean.

The first five counts below are individual absolute weights out of
17,301,504 across the three FFN projections. The final two are counts
of channels out of 11,264. All thresholds are strict and cumulative.

| Recipe | Zero | < 1e-8 | < 1e-6 | < 1e-4 | < 1e-2 | Min L2 | Activity < 1e-2 | Relative < 1e-2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global PE3 | 0 | 4 | 451 | 42,648 | 4,167,999 | 0.221521 | 173 | 0 |
| Global PE6 | 0 | 2 | 414 | 41,400 | 4,076,343 | 0.234104 | 0 | 0 |
| Global PE3 + R | 0 | 3 | 365 | 38,701 | 3,801,294 | 0.285016 | 0 | 0 |
| Global PE3 + RC | 0 | 1 | 341 | 36,364 | 3,588,724 | 0.442867 | 0 | 0 |
| Global PE3 + C | 0 | 6 | 353 | 36,903 | 3,647,500 | 0.401661 | 0 | 0 |
| Hybrid PE3 | 0 | 3 | 426 | 41,634 | 4,064,936 | 0.219828 | 0 | 0 |
| Hybrid PE3 + R | 0 | 2 | 393 | 38,828 | 3,812,461 | 0.260785 | 1 | 0 |
| Hybrid PE3 + RC | 0 | 2 | 387 | 36,292 | 3,597,846 | 0.459720 | 0 | 0 |
| Hybrid PE3 + C | 0 | 5 | 405 | 36,137 | 3,600,964 | 0.422360 | 0 | 0 |
| Hybrid PE3 + FFN R | 0 | 6 | 382 | 38,694 | 3,793,595 | 0.265697 | 0 | 0 |

<details>
<summary>Numerical checks and SHA-256 receipts</summary>

A direct FP64 reference checked the raw preconditioned matrices on both
FFN shapes and four heads per attention layout. Inputs included a zero
head, zero rows and columns, and unequal head scales. Across R, RC and C
the largest absolute errors were 1.688e-7 on CPU and 4.544e-8 on Metal.

We also adapted the [packed two-step check](../scripts/verify_river.py).
For each mode and FFN-only R, the reference recovered gradients from
successive moments and applied the PE3 polynomial to FP64 singular
values. It split O on input columns before scaling. Across all 28
hidden matrices in each case, the largest absolute difference in
updated weights was 7.866e-9 on CPU and 8.391e-9 on Metal.

| Recipe | SHA-256 of exported weights |
| --- | --- |
| Global PE3 | `b7080470c2178ad0cbf8a177f2b29fafe1c494b87950425cb1ba2cc00589dd6d` |
| Global PE6 | `748a6cb435f07face2150458dc192b0fbe95cc334fdd0163b7321ea7cd9372f0` |
| Global PE3 + R | `57e5926c75820e703393748655f39dabe000a50be8773d6de5ecf7e8d4e47664` |
| Global PE3 + RC | `3e986395c4c4836d1db4784ffbf77d2af055a832955793e623f8f670ed87806b` |
| Global PE3 + C | `2ddeea322a9f63432f22753b23ad8aaa51d474f2977a7ee5c7d40162f83f71d8` |
| Hybrid PE3 | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |
| Hybrid PE3 + R | `6d079b55947e34648ad308d0a1a2b1cdea51d64b397f8d2ce564f5a0a381317c` |
| Hybrid PE3 + RC | `42abbf2ecee5a93dcf571f1443e5bbb83f04eff1e3ecf3fef31cf136fcfd282d` |
| Hybrid PE3 + C | `a3afe6f7eb041b6f3c9de323e21c0ed3f5c9871197b946a68f1687a172f748a4` |
| Hybrid PE3 + FFN R | `2888d7a3edc8aa635318bb73fee7d4904e6dee3f53d6c1e2e4de1e6b44ca8fd9` |

The [River-1 hashes](#run-ledger-and-sha-256-receipts) for the tokenizer,
training windows, evaluation documents and targets were unchanged.

| Artifact | SHA-256 |
| --- | --- |
| Global PE3 screening control | `043fa9ba295a4ed683706555a95370184e776a3cf8bab566cdda1cf25911d3e6` |
| Production control | `528d04035146471429c77784eee9d3f7e8f5c6130257305be70949756f0fcd2d` |
| MuonEq AOT | `6a02c9edd2f12be90a271c9afa1c37e35501ab0798b3feae8b74c1fa3e75f1bb` |
| Global C warning replay | `b9d390b8481fb355af4979806321aa0d3cdbca3f8b7142ce6da34ffe3c79213f` |
| Confirmation lock | `4f6de51725850e69c763624950d56daf8ea01d0f1dcb6ea04ea060d922b2ac70` |

</details>

### Reproduce the retained comparison

Add `"muon_eq_columns": true` to the [hybrid decoder](training.md#pretrain-a-hybrid-decoder)
to enable C. The default stays off. The retained build reproduced the
C confirmation exports and all step metrics used for replay on both
seeds. With C disabled it reproduced the seed-42 champion. The
confirmation timings above are for the screening implementations.
A separate attempt to reuse the existing unit-normalization kernel
for FFN R diverged at step 2 and hit the guard at step 793 (34.25315
vs 11.473121). Its results are excluded from the FFN R rows.

Using the [same shards and dependencies](#reproduce-the-retained-recipe),
the following commands compare the champion and C. Only the last scores
validation. Output goes to fresh `.build/river-1/muoneq-*` directories.

```sh
make aot
uv run scripts/verify_river.py
uv run scripts/bench_river.py full --muoneq
uv run scripts/bench_river.py confirm --muoneq
```

## M4 Max Metal profile and MFU

### Where the baseline spends GPU time

The 34,097,664-parameter hybrid PE3 model uses six W=32 layers and two
global layers at full depth. C adds column equalization. Each step packs
two 512-token examples. The measurements below use the 32-core M4 Max,
the `08f3bdc` kernels, seed 42 and the first 256 FineWeb-Edu windows.
The 128-step profiling schedule switches from four to eight layers at
step 52. We exclude warmup and the depth transition from the samples.

For attribution, a separate build puts each dispatch in its own serial
compute encoder in the same command buffer. Metal timestamp counter
attachments bracket each encoder. We sum the resolved nanoseconds by
pipeline and position in the dispatch sequence, then average per step.
The denominator is the command buffer's GPU end minus start time.
The gap includes encoder boundaries and other time outside those samples.
Splitting encoders changes scheduling and adds overhead. All speed and
MFU comparisons below use ordinary, single-encoder builds.

Each layer issues seven forward projections, seven dX and seven dW
products. **Decoder replay costs 0 ms** here. All layer traces fit and
there are no extra layer forwards in reverse. The head separately
recomputes eight FP32 logits panels. We separate those products from
Polar Express even though they share pipeline names. Local and global
attention share kernels and follow opposite layer orders on the two
passes. Norm includes fused RoPE. The residual row includes depth
queries, branch sums and gradient accumulation.

#### Eight layers, steps 65–128

| Stage | PE3 calls | ms/step | GPU % | C calls | ms/step | GPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar Express GEMMs | 504 | 22.09146 | 29.26 | 504 | 22.12617 | 28.63 |
| GEMM dW | 56 | 8.75613 | 11.60 | 56 | 8.71194 | 11.27 |
| GEMM forward | 56 | 7.37484 | 9.77 | 56 | 7.39645 | 9.57 |
| GEMM dX | 56 | 7.22388 | 9.57 | 56 | 7.21091 | 9.33 |
| Depth and residuals | 150 | 5.05457 | 6.70 | 150 | 5.05220 | 6.54 |
| Muon momentum, direction, transpose, update | 184 | 3.81237 | 5.05 | 184 | 3.78803 | 4.90 |
| GPU time outside samples | 0 | 2.97921 | 3.95 | 0 | 3.36015 | 4.35 |
| Norm/RoPE | 182 | 2.79096 | 3.70 | 182 | 2.78605 | 3.61 |
| Polar reductions, scaling, polynomial | 392 | 2.77103 | 3.67 | 392 | 2.78193 | 3.60 |
| AdamW | 153 | 2.09309 | 2.77 | 153 | 2.08892 | 2.70 |
| Gradient norm and clip | 109 | 1.63372 | 2.16 | 109 | 1.61606 | 2.09 |
| Column equalization | 0 | 0.00000 | 0.00 | 112 | 1.46396 | 1.89 |
| SwiGLU | 16 | 1.15107 | 1.52 | 16 | 1.14147 | 1.48 |
| Vocabulary recompute | 8 | 1.04644 | 1.39 | 8 | 1.04530 | 1.35 |
| Vocabulary dW | 8 | 1.04839 | 1.39 | 8 | 1.04298 | 1.35 |
| Vocabulary forward | 8 | 1.04924 | 1.39 | 8 | 1.04274 | 1.35 |
| Vocabulary dX | 8 | 1.00615 | 1.33 | 8 | 1.01374 | 1.31 |
| Global dK/dV | 2 | 0.80169 | 1.06 | 2 | 0.81720 | 1.06 |
| Global dQ | 2 | 0.81288 | 1.08 | 2 | 0.81608 | 1.06 |
| Local dQ | 6 | 0.57188 | 0.76 | 6 | 0.56549 | 0.73 |
| Local dK/dV | 6 | 0.42574 | 0.56 | 6 | 0.42086 | 0.54 |
| Cross-entropy, merge and accumulation | 31 | 0.40111 | 0.53 | 31 | 0.39882 | 0.52 |
| Global forward | 2 | 0.27653 | 0.37 | 2 | 0.27606 | 0.36 |
| Local forward | 6 | 0.20968 | 0.28 | 6 | 0.20817 | 0.27 |
| Embedding | 2 | 0.10887 | 0.14 | 2 | 0.10938 | 0.14 |
| **Total** | 1947 | 75.49095 | 100 | 2059 | 77.28105 | 100 |

<details>
<summary>Shallow phase</summary>

#### Four layers, steps 12–43

| Stage | PE3 calls | ms/step | GPU % | C calls | ms/step | GPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar Express GEMMs | 252 | 11.10963 | 27.93 | 252 | 11.07179 | 27.29 |
| GEMM dW | 28 | 4.37484 | 11.00 | 28 | 4.39497 | 10.83 |
| GEMM forward | 28 | 3.68441 | 9.26 | 28 | 3.70223 | 9.12 |
| GEMM dX | 28 | 3.61282 | 9.08 | 28 | 3.58673 | 8.84 |
| AdamW | 81 | 2.03688 | 5.12 | 81 | 2.01932 | 4.98 |
| Muon momentum, direction, transpose, update | 92 | 1.90217 | 4.78 | 92 | 1.90001 | 4.68 |
| Depth and residuals | 76 | 1.87495 | 4.71 | 76 | 1.83700 | 4.53 |
| Norm/RoPE | 94 | 1.44972 | 3.64 | 94 | 1.45765 | 3.59 |
| Polar reductions, scaling, polynomial | 196 | 1.41577 | 3.56 | 196 | 1.38029 | 3.40 |
| Vocabulary recompute | 8 | 1.04876 | 2.64 | 8 | 1.05591 | 2.60 |
| Vocabulary forward | 8 | 1.04259 | 2.62 | 8 | 1.03457 | 2.55 |
| Vocabulary dX | 8 | 1.00854 | 2.54 | 8 | 1.01700 | 2.51 |
| Vocabulary dW | 8 | 1.01552 | 2.55 | 8 | 1.01032 | 2.49 |
| Gradient norm and clip | 57 | 0.91671 | 2.30 | 57 | 0.93177 | 2.30 |
| GPU time outside samples | 0 | 0.71260 | 1.79 | 0 | 0.84303 | 2.08 |
| Column equalization | 0 | 0.00000 | 0.00 | 56 | 0.74820 | 1.84 |
| SwiGLU | 8 | 0.54576 | 1.37 | 8 | 0.54495 | 1.34 |
| Global dK/dV | 1 | 0.40594 | 1.02 | 1 | 0.41633 | 1.03 |
| Global dQ | 1 | 0.40374 | 1.01 | 1 | 0.41137 | 1.01 |
| Cross-entropy, merge and accumulation | 31 | 0.39716 | 1.00 | 31 | 0.38803 | 0.96 |
| Local dQ | 3 | 0.27873 | 0.70 | 3 | 0.27199 | 0.67 |
| Local dK/dV | 3 | 0.21424 | 0.54 | 3 | 0.21217 | 0.52 |
| Global forward | 1 | 0.13658 | 0.34 | 1 | 0.13956 | 0.34 |
| Local forward | 3 | 0.10788 | 0.27 | 3 | 0.10363 | 0.26 |
| Embedding | 2 | 0.08734 | 0.22 | 2 | 0.09585 | 0.24 |
| **Total** | 1017 | 39.78327 | 100 | 1073 | 40.57468 | 100 |

</details>

<details>
<summary>Full-depth dispatch timings by kernel</summary>

Names omit the common `blood_` prefix. These are the same samples
grouped by symbol. Times sum all calls to each kernel in a step.

| Kernel | PE3 ms | GPU % | C ms | GPU % |
| --- | ---: | ---: | ---: | ---: |
| `matmul_epilogue_train_linear` | 16.05283 | 21.26 | 16.07057 | 20.79 |
| `matmul_outer_train_f16_dense` | 8.75613 | 11.60 | 8.71194 | 11.27 |
| `matmul_train_f16_dense` | 7.37484 | 9.77 | 7.39645 | 9.57 |
| `matmul_transposed_train_f16_dense` | 7.22388 | 9.57 | 7.21091 | 9.33 |
| `matmul_outer_epilogue_train_linear` | 5.62560 | 7.45 | 5.64458 | 7.30 |
| `matmul_transposed_epilogue_train_linear` | 4.56326 | 6.04 | 4.55577 | 5.90 |
| `update_pre_moment` | 3.12282 | 4.14 | 3.12595 | 4.04 |
| `reduce_pre_sum` | 2.95620 | 3.92 | 2.96251 | 3.83 |
| `update_pre_res_dx` | 1.71435 | 2.27 | 1.70501 | 2.21 |
| `update_pre_muon` | 1.51463 | 2.01 | 1.50089 | 1.94 |
| `dq_flash_128_causal` | 1.38476 | 1.83 | 1.38157 | 1.79 |
| `dkv_flash_128_causal` | 1.22743 | 1.63 | 1.23806 | 1.60 |
| `map_pre_unit` | 1.13780 | 1.51 | 1.12611 | 1.46 |
| `reduce_pre_dw` | 1.11916 | 1.48 | 1.11210 | 1.44 |
| `reduce_pre_res_dq` | 1.01077 | 1.34 | 1.01417 | 1.31 |
| `reduce_pre_eq_col` | 0.00000 | 0.00 | 0.88211 | 1.14 |
| `map_swiglu_dx` | 0.79758 | 1.06 | 0.79405 | 1.03 |
| `reduce_pre_res_slope` | 0.65380 | 0.87 | 0.65035 | 0.84 |
| `update_pre_adam` | 0.61261 | 0.81 | 0.59651 | 0.77 |
| `map_pre_eq` | 0.00000 | 0.00 | 0.58185 | 0.75 |
| `map_pre_direction` | 0.50184 | 0.66 | 0.50071 | 0.65 |
| `map_pre_norm` | 0.48844 | 0.65 | 0.48572 | 0.63 |
| `flash_128_causal` | 0.48622 | 0.64 | 0.48423 | 0.63 |
| `reduce_pre_res_stats` | 0.44396 | 0.59 | 0.44626 | 0.58 |
| `map_pre_res_read` | 0.38754 | 0.51 | 0.38560 | 0.50 |
| `map_swiglu` | 0.35349 | 0.47 | 0.34742 | 0.45 |
| `reduce_squares` | 0.32367 | 0.43 | 0.33145 | 0.43 |
| `map_pre_polynomial` | 0.30805 | 0.41 | 0.30678 | 0.40 |
| `simd_pre_head_dx` | 0.29301 | 0.39 | 0.29019 | 0.38 |
| `map_scaled_sum` | 0.27890 | 0.37 | 0.27671 | 0.36 |
| `map_pre_dx` | 0.22502 | 0.30 | 0.22710 | 0.29 |
| `update_pre_accum` | 0.19631 | 0.26 | 0.19982 | 0.26 |
| `map_pre_columns` | 0.19230 | 0.25 | 0.19036 | 0.25 |
| `map_pre_res_write` | 0.18299 | 0.24 | 0.18742 | 0.24 |
| `update_pre_clear` | 0.17772 | 0.24 | 0.18210 | 0.24 |
| `update_pre_dlogit` | 0.17024 | 0.23 | 0.17311 | 0.22 |
| `map_pre_transpose` | 0.15357 | 0.20 | 0.15289 | 0.20 |
| `reduce_pre_dot` | 0.14936 | 0.20 | 0.14913 | 0.19 |
| `reduce_pre_logits` | 0.12496 | 0.17 | 0.11940 | 0.15 |
| `update_pre_embed` | 0.08420 | 0.11 | 0.08087 | 0.10 |
| `map_pre_res_weight` | 0.08051 | 0.11 | 0.07977 | 0.10 |
| `map_pre_embed` | 0.02468 | 0.03 | 0.02851 | 0.04 |
| `pack_pre_merge` | 0.02200 | 0.03 | 0.01993 | 0.03 |
| `reduce_pre_loss` | 0.01163 | 0.02 | 0.01134 | 0.01 |
| `map_pre_clip` | 0.00270 | 0.00 | 0.00259 | 0.00 |

</details>

### How to read live MFU

The CLI, dashboard and metrics view display positive `mfu` values
as percentages. [Pretraining](../src/train/pretrain.blood) writes a
fraction to `metrics.jsonl`. For each step it divides `model_flops`
(6 × active parameters × processed positions) by elapsed step seconds
and the device's FP32 peak in FLOP/s. On this machine `peak_tflops`
is 32 × 128 × 2 × 1.578 GHz = 12.926976 TFLOP/s. Unknown peaks and
unavailable estimates stay hidden. LoRA and rollout token counts omit
masked inputs and cannot distinguish frozen, cached, reference and
trainable passes. They do not support the same 6N estimate.

Run MFU divides the sum of step FLOPs by the sum of step seconds times
peak. Throughput uses the same seconds. Wall time also includes startup,
checkpointing and export, excluding tokenizer fitting and validation.
The FP16 comparison uses twice the FP32 peak, 25.853952 TFLOP/s. Both
columns use identical useful FLOPs, excluding optimizer and replay work.
Neither measures the fraction of instructions executed at that precision.

### Lossless systems comparison

We used [River's training and evaluation functions](../scripts/bench_river.py)
with the pinned 8,192-entry tokenizer, 2,048 windows and 1,024 updates
per run. The first 409 steps use 21,243,392 active parameters, the
remaining 615 use 34,097,664. Each step processes 1,024 positions.
The two AOT binaries use the same 238 kernels. We screened triangular
Gram products, alternating FP16 matrix panels and separate residual
plane updates. None consistently improved the short comparisons.

The candidate keeps up to eight FP32 logits panels until the reverse
pass, then overwrites each with its derivative. It keeps panel order,
softmax merging and gradient accumulation unchanged. This costs up to
32 MiB, capped at 1/512 of the GPU working set with a full scratch slab
left in reserve. Larger heads still stream. On this model the cache
removes eight forward GEMMs per update. Peak full-depth scratch rises
from 463.96 to 467.96 MiB for PE3 and 463.97 to 467.97 MiB for C.
The shallow phase rises from 250.18 to 279.34 MiB for PE3 and
250.19 to 279.35 MiB for C.

We fixed binary hashes, input hashes and run order before training.
For default PE3, seed 42 runs baseline/candidate, candidate/baseline,
baseline/candidate. C reverses each pair. Seed 1337 gets one fresh
pair per recipe in the opposite order from the first round. Seed 1337
was excluded from this sprint's tuning and used in earlier River work.
The tables report per-column medians for seed 42 and single runs for
1337. Validation uses all 218,130 labels over 961,928 UTF-8 bytes.

| Seed | Recipe | Build | Wall s | tok/s | FP32 MFU | FP16 MFU | GPU ms/step | Peak MiB | BPB | 4,096 BPB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | PE3 | 08f3bdc | 67.801235 | 16015.36 | 21.5299% | 10.7649% | 61.76709 | 1330.60 | 1.990469699809 | 2.237618627935 |
| 42 | PE3 | Cache | 66.587733 | 16312.38 | 21.9292% | 10.9646% | 60.65718 | 1331.03 | 1.990469699809 | 2.237618627935 |
| 42 | PE3 + C | 08f3bdc | 69.679564 | 15568.29 | 20.9289% | 10.4644% | 63.58907 | 1330.67 | 1.983413822587 | 2.226275171226 |
| 42 | PE3 + C | Cache | 67.449496 | 16071.26 | 21.6050% | 10.8025% | 61.50614 | 1329.63 | 1.983413822587 | 2.226275171226 |
| 1337 | PE3 | 08f3bdc | 68.081371 | 15997.12 | 21.5054% | 10.7527% | 61.87401 | 1329.00 | 1.999413575186 | 2.238392004444 |
| 1337 | PE3 | Cache | 66.932597 | 16309.62 | 21.9255% | 10.9627% | 60.61847 | 1330.80 | 1.999413575186 | 2.238392004444 |
| 1337 | PE3 + C | 08f3bdc | 68.906476 | 15736.25 | 21.1547% | 10.5773% | 62.82624 | 1328.75 | 1.991292252418 | 2.230676679908 |
| 1337 | PE3 + C | Cache | 67.650216 | 16040.96 | 21.5643% | 10.7822% | 61.65670 | 1329.47 | 1.991292252418 | 2.230676679908 |

For PE3 the three wall times in seconds were 67.6569, 67.8012, 68.0119
before and 67.8624, 66.3359, 66.5877 after. The first pair was slower
by 0.2055 s. For C they were 69.6796, 72.5479, 68.8001 before and
67.4495, 66.8930, 67.4584 after. Timing variation exceeds the cost
of the eliminated GEMMs in some pairs. The median gains apply to this
workload and device.

The following phase means exclude the first 11 steps and step 410,
which performs the depth copy. Each value is the median across the
three seed-42 runs. The whole-run table above includes all steps.

| Recipe | Build | Layers | Step ms | GPU ms | FP32 MFU | FP16 MFU | Dispatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PE3 | 08f3bdc | 4 | 41.48754 | 39.82621 | 24.3366% | 12.1683% | 1017 |
| PE3 | Cache | 4 | 40.54951 | 38.86761 | 24.8996% | 12.4498% | 1009 |
| PE3 | 08f3bdc | 8 | 79.04073 | 76.68884 | 20.5035% | 10.2517% | 1947 |
| PE3 | Cache | 8 | 77.47981 | 75.18900 | 20.9166% | 10.4583% | 1939 |
| PE3 + C | 08f3bdc | 4 | 42.27251 | 40.54287 | 23.8847% | 11.9424% | 1073 |
| PE3 + C | Cache | 4 | 41.03383 | 39.23402 | 24.6057% | 12.3029% | 1065 |
| PE3 + C | 08f3bdc | 8 | 81.32861 | 78.99198 | 19.9267% | 9.9634% | 2059 |
| PE3 + C | Cache | 8 | 78.75915 | 76.36063 | 20.5768% | 10.2884% | 2051 |

### Numerical checks and sprint receipts

The [independent FP64 check](../scripts/verify_river.py) ran PE3, PE6
and PE3 + C on CPU and Metal. Each case checked 110 gradient probes
and 28 matrix updates. On Metal the maximum relative gradient error
was 1.051e−6 and the largest absolute update error was 1.857e−8.
Dense-reference tests cover cached heads with 8,192 and 7,169 classes
and streaming heads with 32,768 and 32,771 classes.

Within each seed and recipe, all 1,024 tuples of loss, gradient norm,
accuracy, tokens, learning rate and model FLOPs matched across builds
and repeats. The exports and inference configurations matched byte for
byte. All 16 runs used one Metal submission per step, with zero scratch
overflows and zero health warnings or gradient spikes. We scored one
export per build, recipe and seed after replay verification.

| Artifact | SHA-256 |
| --- | --- |
| PE3, seed 42, both exports | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |
| PE3 + C, seed 42, both exports | `a3afe6f7eb041b6f3c9de323e21c0ed3f5c9871197b946a68f1687a172f748a4` |
| PE3, seed 1337, both exports | `b3b26e4700e675d989f28df2c27063b959f507443b6afc650b5d5a0ff93de4ac` |
| PE3 + C, seed 1337, both exports | `268c60b1ad09df72bc45f5fdbc5a472d72d6c31131d6175988cff5eb20d2a76a` |
| Baseline AOT | `ffbcbf059cda78a1ba1e7d75ff70dd97ef294ab46ed6684ebb84652760129c48` |
| Cache AOT | `f19a5b948d308d92b83e771605c358a42fb8e46af782efdf3d11578da1a23d18` |
| Profiling AOT | `7e5da8bde77036e2127d82184b8d11debdb4a8461be734f20cc6a4e4ca873b16` |
| PE3 timestamp CSV | `0fd82a935e54a4d061bf9f9cef7149734d68b987b362d992f8c00616f7593631` |
| PE3 + C timestamp CSV | `6d2898cfb2ed6d31fc5c0788e18d2c3c26dc8fa430c2017aead605ae7d13f314` |
| Comparison lock | `c7e622a02e4d50d7db7f5256f5b6c3e8eb87024a65abe55f08f1494f9b09fa9e` |
| Metrics and weights digest ledger | `f2b30b92571c4ea7de578052b3e6664046670c5501c77ff91c24c661e4a6ab98` |
| Tokenizer | `8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9` |
| Windows | `1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417` |
| Validation shard | `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34` |

## Batched Polar Express and fused resident optimizers on M4 Max

The batched build beat `525b27a` in all 12 paired wall-time comparisons.
Median throughput rose 5.61–6.83% across both recipes and seeds. Each
pair produced identical weights and optimizer state. **Polar Express
stays FP32.** Both lower-precision trials failed the stability gate.

### What changed

The resident update still clips the complete gradient in its original
order. It writes each Nesterov direction directly into a slice of a
temporary batch. Matrices share a batch only when shape, head width,
orientation and polynomial agree. Q/K/V split by output rows. Each O
matrix is transposed independently after column equalization. Each head
or whole FFN matrix keeps its own norm, spectral bound and polynomial.
The last update uses the original tensor's gain and weight plane.

The 8 MiB limit applies to packed directions. A single larger tensor
keeps its existing allocation. The grid holds at most 256 matrices.
Single-matrix reductions with a partial final 1,024-element block
stay separate when batching would change the summation order. There
are no extra persistent optimizer slots. At full depth the 56 tensors
form 16 groups and issue 144 Polar GEMMs instead of 504.

The Metal compiler's `update_multi_` entries let one thread update
disjoint slices at the same index. AdamW updates the weight and both
moments in one pass. Muon updates its momentum and emits the direction
in one pass. Explicit fused multiply-adds preserve the split kernels'
rounding order. A rejected gradient leaves all persistent planes intact.
Streamed quantized slots retain their separate moment encoding.

### Decisions

| Candidate | Decision | Evidence |
| --- | --- | --- |
| FP16 Polar operands | DROP | Seed 42 PE3 regressed on short BPB and gained 251 dormant units. C gained 139. |
| BF16 Polar operands | DROP | Long-context BPB regressed in all four cases. Both seed-42 recipes gained dormant units. |
| FP32 cross-layer and cross-projection batching | KEEP | Independent matrix and head reductions. Full-depth Polar reduction, scaling and polynomial calls fell from 392 to 112. |
| Fused resident AdamW | KEEP | 153 → 51 calls. Both moments and weights matched the reference. |
| Fused Muon momentum and direction | KEEP | 112 → 56 calls before transpose and weight updates. |
| Batched equalization | KEEP | 112 → 32 calls. The column sum must finish before scaling. |
| Further unit, polynomial and weight fusion | DEFER | The norm, Gram and final direction have consumers in separate dispatches. No additional fusion was timed. |
| Depth and residuals | DEFER | The depth weights feed both the forward read and backward slope. The existing 150 calls remain unchanged. |

The seed-42 screen used 128 updates per run and reversed build order on
the second pass. These are averages of the two full-depth GPU means
for steps 65–128, in ms/step. The isolated timings varied with order.
The matched counters below separate each stage's contribution.

| Build | PE3 | C |
| --- | ---: | ---: |
| 525b27a | 69.14035 | 79.92960 |
| AdamW only | 69.24125 | 78.58535 |
| Muon only | 68.37420 | 78.19205 |
| Both fusions | 67.74700 | 77.13035 |
| Both + 4 MiB batches | 65.13950 | 73.29105 |
| Both + 8 MiB batches | 63.53665 | 72.37845 |
| Both + 16 MiB batches | 63.50310 | 72.43555 |

The 8 and 16 MiB settings differed by less than 0.06 ms in each
recipe. Peak full-depth scratch for C was 488.29 versus 596.65 MiB.
We selected 8 MiB before the full alternating comparison. Seed 1337
was excluded from tuning and had been used in prior River work.

### Verification and protocol

The [FP64 audit](../scripts/verify_river.py) differentiates the loss
independently in PyTorch and uses an SVD for each Polar update. For
PE3, PE6 and PE3 + C on each backend, it checked 110 gradient probes,
28 Muon matrices, 27 AdamW tensors, 55 first moments and 27 variances.
The [lane tests](../src/train/river_tests.blood) also check the fused
outputs and rectangular batched transposes directly on CPU and Metal.

| Backend | Max relative gradient error | Muon max abs | AdamW max abs | First moment max abs | Variance max abs |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8.014e-7 | 2.862e-8 | 6.738e-8 | 2.378e-8 | 2.090e-9 |
| Metal | 1.051e-6 | 2.711e-8 | 6.595e-8 | 2.764e-8 | 2.010e-9 |

We rebuilt the baseline from `525b27a` and locked both AOT hashes,
the tokenizer, windows, validation hash and run order. Each run used
[River's hybrid PE3 recipe](../scripts/bench_river.py), with C denoting
`muon_eq_columns: true`. The 2,048 FineWeb-Edu windows gave 1,024 steps
of 1,024 labels each. Depth rose from four to eight layers at step 410.
All 24 runs had one Metal submission per step, zero scratch overflow,
zero gradient spikes and no health warnings. Loss, gradient norm,
accuracy, tokens, learning rate and model FLOPs matched at every step
within each seed and recipe. We scored one verified export per build,
recipe and seed on all 218,130 labels in 961,928 held-out UTF-8 bytes.
Dormancy matched the control in every case.

Tokens/s and MFU use summed step time. Wall time includes startup,
checkpointing and export, excluding tokenization and validation. Both
MFU columns use the same sum of six times active parameters times
positions, divided by step seconds and either 12.926976 TF/s (FP32)
or 25.853952 TF/s (FP16). Optimizer arithmetic earns no extra FLOPs.

### Alternating pairs on FineWeb-Edu

Per-column medians of three runs. All six exports per row pair have identical weights and optimizer checkpoints. BPB at 4,096 covers the same final 512 labels per eligible document.

| Seed | Recipe | Build | Wall s | tok/s | FP32 MFU | FP16 MFU | GPU ms/step | Peak MiB | BPB | 4,096 BPB | Dormant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | PE3 | 525b27a | 66.180196 | 16331.97 | 21.9555% | 10.9778% | 60.52940 | 1329.44 | 1.990469699809 | 2.237618627935 | 1 |
| 42 | PE3 | Batched | 62.658036 | 17248.00 | 23.1870% | 11.5935% | 57.32386 | 1329.10 | 1.990469699809 | 2.237618627935 | 1 |
| 42 | PE3 + C | 525b27a | 67.894258 | 15948.37 | 21.4398% | 10.7199% | 61.99462 | 1329.10 | 1.983413822587 | 2.226275171226 | 0 |
| 42 | PE3 + C | Batched | 63.393456 | 17036.92 | 22.9032% | 11.4516% | 58.06545 | 1329.02 | 1.983413822587 | 2.226275171226 | 0 |
| 1337 | PE3 | 525b27a | 66.484131 | 16263.60 | 21.8636% | 10.9318% | 60.75405 | 1329.06 | 1.999413575186 | 2.238392004444 | 0 |
| 1337 | PE3 | Batched | 62.638036 | 17280.61 | 23.2308% | 11.6154% | 57.23642 | 1328.99 | 1.999413575186 | 2.238392004444 | 0 |
| 1337 | PE3 + C | 525b27a | 67.776277 | 15992.42 | 21.4991% | 10.7495% | 61.80847 | 1329.39 | 1.991292252418 | 2.230676679908 | 0 |
| 1337 | PE3 + C | Batched | 63.466090 | 16996.19 | 22.8484% | 11.4242% | 58.18140 | 1329.06 | 1.991292252418 | 2.230676679908 | 0 |

Pair order for PE3 at seed 42 was AB, BA, AB with A as the baseline. Switching recipe or seed reverses each pair. The table shows baseline → candidate wall seconds in round order.

| Seed | Recipe | Pair 1 | Pair 2 | Pair 3 | Median wall reduction | Throughput gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | PE3 | 66.1802 → 63.4691 | 66.0826 → 62.0701 | 66.3665 → 62.6580 | 5.32% | 5.61% |
| 42 | PE3 + C | 67.8943 → 64.3899 | 71.7007 → 62.7581 | 66.8043 → 63.3935 | 6.63% | 6.83% |
| 1337 | PE3 | 66.4841 → 62.8639 | 67.7871 → 62.5176 | 66.0187 → 62.6380 | 5.78% | 6.25% |
| 1337 | PE3 + C | 67.7763 → 64.4513 | 68.1259 → 63.4661 | 67.1656 → 63.4309 | 6.36% | 6.28% |

Ordinary encoder phase means exclude steps 1–11 and the depth copy at step 410. Each column reports the median of the three means, or the median peak for scratch.

| Seed | Recipe | Layers | Step ms | GPU ms | tok/s | FP32 MFU % | FP16 MFU % | Scratch MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | PE3 | 4 | 40.45 → 38.32 | 38.73 → 36.66 | 25316.03 → 26723.12 | 24.96 → 26.35 | 12.48 → 13.17 | 279.34 → 294.60 |
| 42 | PE3 | 8 | 77.63 → 73.33 | 75.22 → 71.11 | 13191.08 → 13963.99 | 20.88 → 22.10 | 10.44 → 11.05 | 467.96 → 488.21 |
| 42 | PE3 + C | 4 | 41.57 → 38.82 | 39.71 → 37.14 | 24631.00 → 26375.55 | 24.29 → 26.01 | 12.14 → 13.00 | 279.35 → 294.70 |
| 42 | PE3 + C | 8 | 79.22 → 74.26 | 76.87 → 72.02 | 12926.84 → 13790.10 | 20.46 → 21.82 | 10.23 → 10.91 | 467.97 → 488.29 |
| 1337 | PE3 | 4 | 40.55 → 38.23 | 38.81 → 36.55 | 25249.80 → 26786.61 | 24.90 → 26.41 | 12.45 → 13.21 | 279.34 → 294.60 |
| 1337 | PE3 | 8 | 77.79 → 73.20 | 75.38 → 71.05 | 13163.53 → 13988.49 | 20.83 → 22.14 | 10.42 → 11.07 | 467.96 → 488.21 |
| 1337 | PE3 + C | 4 | 41.23 → 38.96 | 39.47 → 37.30 | 24835.84 → 26283.68 | 24.49 → 25.92 | 12.24 → 12.96 | 279.35 → 294.70 |
| 1337 | PE3 + C | 8 | 79.03 → 74.36 | 76.64 → 72.13 | 12956.42 → 13770.48 | 20.51 → 21.79 | 10.25 → 10.90 | 467.97 → 488.29 |

### Reduced precision screening

Each discarded precision ran 1,024 updates per seed and recipe. The experimental builds rounded both operands in all nine Polar products per tensor to FP16 or BF16, retaining FP32 accumulation, epilogues and vocabulary products. Dormancy counts SwiGLU units below 10% of their layer mean on the fixed 32-window probe. Lower BPB is better.

| Seed | Recipe | Operands | BPB | 4,096 BPB | Dormant | Spikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | PE3 | FP16 | 1.991229737341 | 2.237513549276 | 252 | 0 |
| 42 | PE3 | BF16 | 1.990451021878 | 2.239919782113 | 35 | 0 |
| 42 | PE3 + C | FP16 | 1.982865124502 | 2.223167650058 | 139 | 0 |
| 42 | PE3 + C | BF16 | 1.983746441057 | 2.229651703279 | 103 | 0 |
| 1337 | PE3 | FP16 | 1.999047153970 | 2.235981567118 | 0 | 0 |
| 1337 | PE3 | BF16 | 1.998747147272 | 2.245257453374 | 0 | 0 |
| 1337 | PE3 + C | FP16 | 1.990824473165 | 2.234024978979 | 0 | 0 |
| 1337 | PE3 + C | BF16 | 1.990592360557 | 2.238457431721 | 0 | 0 |

### Metal timestamp profiles

These are fresh paired profiles of the 32-core M4 Max. Three alternating
pairs per recipe used seed 42, 256 windows and the same 128-step schedule
as the screen. We repeated the initial profile after observing a concurrent
build during the C baseline. Only the three isolated pairs appear here.
Each profiling binary used the same embedded Metal IR as its ordinary
build. All 12 profiled checkpoints matched their screen controls.

The tables report mean GPU ms/step over 192 full-depth and 96 shallow
steps per build and recipe. Each dispatch ran in a separate serial encoder
with timestamp counter attachments. The total uses command-buffer GPU
end minus start. The difference from the sum of samples appears as time
outside samples. Encoder boundaries change scheduling, so use the
ordinary runs above for wall time, throughput and MFU. Clipping is
separate from the five optimizer stages.

#### Eight layers, steps 65–128

| Stage | PE3 calls | PE3 before | PE3 after | C calls | C before | C after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar GEMMs | 504 → 144 | 22.23674 | 17.95513 | 504 → 144 | 22.72709 | 18.52885 |
| GEMM dW | 56 | 8.75676 | 8.96171 | 56 | 8.91465 | 9.21363 |
| GEMM forward | 56 | 7.43170 | 7.48395 | 56 | 7.52324 | 7.73147 |
| GEMM dX | 56 | 7.26052 | 7.43684 | 56 | 7.40882 | 7.63918 |
| Depth and residuals | 150 | 5.08740 | 5.11309 | 150 | 5.12315 | 5.17485 |
| Muon momentum, direction, transpose, update | 184 → 114 | 3.81211 | 2.68150 | 184 → 114 | 3.79827 | 2.66472 |
| GPU time outside samples | 0 | 2.27405 | 1.11327 | 0 | 3.05400 | 1.35310 |
| Norm/RoPE | 182 | 2.81200 | 2.83673 | 182 | 2.84690 | 2.87952 |
| Polar reductions, scaling, polynomial | 392 → 112 | 2.81246 | 2.01037 | 392 → 112 | 2.83970 | 1.88436 |
| AdamW | 153 → 51 | 2.27101 | 1.48610 | 153 → 51 | 2.28937 | 1.48909 |
| Gradient norm and clip | 109 | 1.64575 | 1.65551 | 109 | 1.65475 | 1.68574 |
| MuonEq-C | 0 | 0.00000 | 0.00000 | 112 → 32 | 1.48240 | 1.27602 |
| SwiGLU | 16 | 1.14281 | 1.14975 | 16 | 1.14108 | 1.15271 |
| Vocabulary forward | 8 | 1.06380 | 1.08705 | 8 | 1.07925 | 1.11147 |
| Vocabulary dX | 8 | 1.01876 | 1.04543 | 8 | 1.02964 | 1.06253 |
| Vocabulary dW | 8 | 1.00611 | 1.03798 | 8 | 1.02258 | 1.05540 |
| Global dQ | 2 | 0.81948 | 0.83302 | 2 | 0.83105 | 0.85620 |
| Global dK/dV | 2 | 0.81873 | 0.81214 | 2 | 0.81145 | 0.83093 |
| Local dQ | 6 | 0.57341 | 0.57583 | 6 | 0.57604 | 0.58434 |
| Cross-entropy, merge and accumulation | 31 | 0.45706 | 0.48218 | 31 | 0.45610 | 0.46638 |
| Local dK/dV | 6 | 0.42232 | 0.42646 | 6 | 0.42964 | 0.43123 |
| Global forward | 2 | 0.27919 | 0.28277 | 2 | 0.28310 | 0.29063 |
| Local forward | 6 | 0.20945 | 0.21297 | 6 | 0.21150 | 0.21903 |
| Embedding | 2 | 0.10140 | 0.09598 | 2 | 0.10456 | 0.09834 |
| **Total GPU** | 1939 → 1127 | 74.31302 | 66.77576 | 2051 → 1159 | 77.63833 | 69.67972 |

Optimizer totals excluding clipping were 31.13231 → 24.13310 ms for PE3 and 33.13683 → 25.84304 ms for C.

#### Four layers, steps 12–43

| Stage | PE3 calls | PE3 before | PE3 after | C calls | C before | C after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar GEMMs | 252 → 81 | 11.07213 | 8.82615 | 252 → 81 | 11.11813 | 8.80803 |
| GEMM dW | 28 | 4.36160 | 4.44704 | 28 | 4.39103 | 4.42787 |
| GEMM forward | 28 | 3.70070 | 3.73493 | 28 | 3.71801 | 3.74028 |
| GEMM dX | 28 | 3.62419 | 3.67050 | 28 | 3.65350 | 3.68603 |
| AdamW | 81 → 27 | 2.00417 | 1.51797 | 81 → 27 | 2.00116 | 1.40851 |
| Depth and residuals | 76 | 1.85144 | 1.85435 | 76 | 1.85742 | 1.87123 |
| Muon momentum, direction, transpose, update | 92 → 58 | 1.90313 | 1.36214 | 92 → 58 | 1.85432 | 1.36157 |
| GPU time outside samples | 0 | 1.01932 | 0.53804 | 0 | 1.54489 | 0.69861 |
| Norm/RoPE | 94 | 1.45742 | 1.47592 | 94 | 1.45995 | 1.48254 |
| Polar reductions, scaling, polynomial | 196 → 63 | 1.39922 | 1.00165 | 196 → 63 | 1.40103 | 0.95041 |
| Vocabulary forward | 8 | 1.06169 | 1.06416 | 8 | 1.05757 | 1.06915 |
| Vocabulary dW | 8 | 1.01501 | 1.02194 | 8 | 1.01830 | 1.02004 |
| Vocabulary dX | 8 | 1.01362 | 1.02708 | 8 | 1.01824 | 1.01839 |
| Gradient norm and clip | 57 | 0.93512 | 0.93245 | 57 | 0.92658 | 0.94266 |
| MuonEq-C | 0 | 0.00000 | 0.00000 | 56 → 18 | 0.73634 | 0.63676 |
| SwiGLU | 8 | 0.55690 | 0.56246 | 8 | 0.56187 | 0.56111 |
| Cross-entropy, merge and accumulation | 31 | 0.43883 | 0.43658 | 31 | 0.43474 | 0.44088 |
| Global dQ | 1 | 0.40670 | 0.41328 | 1 | 0.41011 | 0.40853 |
| Global dK/dV | 1 | 0.40792 | 0.40372 | 1 | 0.40020 | 0.40405 |
| Local dQ | 3 | 0.27705 | 0.28009 | 3 | 0.27676 | 0.27942 |
| Local dK/dV | 3 | 0.21055 | 0.21325 | 3 | 0.21222 | 0.21205 |
| Global forward | 1 | 0.13681 | 0.14029 | 1 | 0.13764 | 0.13932 |
| Local forward | 3 | 0.10718 | 0.11049 | 3 | 0.10654 | 0.10981 |
| Embedding | 2 | 0.09713 | 0.09511 | 2 | 0.09948 | 0.09875 |
| **Total GPU** | 1009 → 617 | 39.05782 | 35.12959 | 1065 → 635 | 40.39604 | 35.77601 |

Optimizer totals excluding clipping were 16.37864 → 12.70792 ms for PE3 and 17.11098 → 13.16528 ms for C.

### Optimizer sprint SHA-256 receipts

The ledger covers all 24 paired runs and eight reduced-precision trials.
Each entry records the metrics, exported weights and final checkpoint
digests. The checkpoint includes the optimizer slots.


| Artifact | SHA-256 |
| --- | ---: |
| 42 PE3 export | `205094a97db9cfe2480d4e3dd9e6976c0e05a970928bce742bdc0b849c04ade4` |
| 42 PE3 checkpoint | `113b864abfbda346bd213b0908ecbeb7977455af4f5f13477a3fb6442874a1c2` |
| 42 PE3 + C export | `a3afe6f7eb041b6f3c9de323e21c0ed3f5c9871197b946a68f1687a172f748a4` |
| 42 PE3 + C checkpoint | `457f3c6553d3d50ee14d79670a9aa5241704f5dc2a6f3134f68f8bc912c50c41` |
| 1337 PE3 export | `b3b26e4700e675d989f28df2c27063b959f507443b6afc650b5d5a0ff93de4ac` |
| 1337 PE3 checkpoint | `2b6245c53d8de1e2360db0f23b1481c475af2a22a5dda85df28c97c210997301` |
| 1337 PE3 + C export | `268c60b1ad09df72bc45f5fdbc5a472d72d6c31131d6175988cff5eb20d2a76a` |
| 1337 PE3 + C checkpoint | `52de8c278b5a80199d54e73ef6b77714e8e0b4b2565dcd07563b22a0c3091e5b` |
| AOT baseline | `f19a5b948d308d92b83e771605c358a42fb8e46af782efdf3d11578da1a23d18` |
| AOT batched | `c2135adfe2efd7caec57346ca7ddcb58b52f15139fa5f3e65377a70635e6ddad` |
| AOT FP16 screen | `84d0c82c0fff488fda659891a392f9832891961df17108cfef4dbdb33363eee6` |
| AOT BF16 screen | `b4ef778e8263290ccd11653dc82e65e2ae452e09c728eb09452583f89a2ee969` |
| Counter baseline | `d5bbef9008751e0b228887623287ede76c6facce960321d113820878af4224be` |
| Counter batched | `b413041daf0837fca768200f7f782863b9828a2547e816dc88881e59a2c8d273` |
| Run order and input lock | `7c72f51de7cb8e66c869db1c7fca3687b16def42b0da4a0eb63012aa223ca9fa` |
| Metrics, exports and checkpoint ledger | `a256ae7810d4dacd9cf15096ea25f46d5c324faca7a29cc479640ff381547ce1` |
| FP64 results | `5a45ada154c41574f986ea29c04c17cf38102d90a04444660d3adc723bcbfb1c` |
| PE3 base counters, CSV rounds 1–3 concatenated | `68e0290f78d3ce5a09918f4aacb9b9c4a4bfcbde4dcc07a3ef015db2a5763279` |
| PE3 final counters, CSV rounds 1–3 concatenated | `4115c5fa0a6a466da5ffedd1a366980663c6ab1096e3ed43e0f9d77ffb028dfe` |
| PE3 + C base counters, CSV rounds 1–3 concatenated | `b8f39010261dc40fc24dab0f70286b62e12739f4fdf79d6ad20a4e4bc8cba73a` |
| PE3 + C final counters, CSV rounds 1–3 concatenated | `8aefd90c5ac850bd8108829b4130e2627b9d74dfe13d98d0559c65de3fe43f4d` |
| Training shard | `9a2b9869b565fc5beb132e0479e2b30d6ea993797476c38ebaa26fe003c6beb4` |
| Tokenizer | `8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9` |
| Windows | `1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417` |
| Validation shard | `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34` |
| 4,096-context suffix labels | `e439d3b9025940e39a96a88647cdf1c0dbd10a7d20057124b803e680b914dbfe` |
