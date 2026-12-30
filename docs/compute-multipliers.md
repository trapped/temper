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
