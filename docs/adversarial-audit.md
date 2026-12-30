# Adversarial audit on Apple M4 Max

We tested the claims in [FineWeb-Edu compute measurements](compute-multipliers.md)
against independent numerical references. The machine had 36 GiB of unified
memory. The audit started at `1591712`. Archived executables reproduced older
training recipes. We kept validation separate from training and tokenizer fitting.

**B3's quality gain reproduced.** The independent decoder matched the
published score within 0.000000007 bits per byte. B3 also beat B2 on
seed 1337, including after excluding every validation document with
a shared 13-word sequence. B0 reached the target on its final update.
B3 reached it at step 362. The published 44.44× mixes two timing
boundaries and several recipe changes.

**The largest numerical defect was in a backward pass.** A Qwen3.5
gate derivative gave 85.408% relative error. A separate attention
rounding error moved over 45,000 weights that should have stayed fixed.
The quantizer also published nonfinite copied tensors. The fixes and
regressions below cover each of these failures.

## Held-out score and overlap

A standalone PyTorch CPU decoder evaluated the seed-42 B3 export in FP64.
It read the safetensors, model config, merge table and raw JSONL directly.
All 218,130 IDs from a byte-level merge implementation agreed with Hugging Face
and the recorded Temper ID digest. Decoding recovered every input byte.
Each document starts with context ID 8189. Each subsequent 512-token chunk
uses one preceding token as context. Every text token contributes once.
BOS, padding, EOS and JSON framing contribute zero labels.

| Quantity | Value |
| --- | ---: |
| Validation documents | 224 |
| Scored UTF-8 bytes | 961,928 |
| Sum of FP64 negative log probabilities, nats | 1,343,062.579999 |
| FP64 BPB, sum divided by bytes × ln(2) | 2.014318871858 |
| Published MLX FP32 scoring path | 2.014318865718 |
| Temper Metal FP32 | 2.014318866632 |
| Temper Metal mixed precision | 2.014318993461 |
| Largest absolute difference from FP64 | 1.22 × 10⁻⁷ |

| JSONL split | SHA-256 |
| --- | --- |
| Train | `9a2b9869b565fc5beb132e0479e2b30d6ea993797476c38ebaa26fe003c6beb4` |
| Validation | `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34` |

The training split contains 8,178 documents. The splits share zero document
IDs, URLs, SHA-256 text hashes or case-folded, whitespace-normalized text hashes.
They share passages. We counted overlapping windows within each document,
counting each validation position once regardless of training frequency.

| Exact unit for a 13-gram | Matched validation windows | Distinct shared | Affected documents |
| --- | ---: | ---: | ---: |
| Whitespace-delimited word | 302 / 153,497 | 297 | 16 |
| SuperBPE token | 900 / 215,442 | 843 | 36 |
| Unicode character | 370,603 / 956,099 | 286,949 | 224 |
| Raw UTF-8 byte | 372,415 / 959,240 | 288,511 | 224 |

The longest verbatim word run was 94 words. Exact word matches covered 530
of 156,185 validation words, reaching 62% of one document. Against only
the windows actually trained on, B0 shared 56 word windows in six documents,
seed-42 B2/B3 shared 31 in three and seed-1337 B2/B3 shared 32 in four.
Excluding the three documents exposed to seed-42 B3 gave 2.015766001 BPB.
Excluding all 16 gave 2.016552848 BPB. Both checks change the document mix,
so neither estimates a causal memorization effect. All headline scores use
the original validation file.

### Replication on a second seed

The original executable trained B2 and B3 again on the same 2,048 new
windows. Seed 1337 controlled initialization and window sampling. Each run
used 1,024 updates and 4,672,073 UTF-8 bytes from the training split.
No hyperparameter was selected using the new result.

| Seed | FP64 B2 BPB | FP64 B3 BPB | B3 − B2 | Delta excluding 16 overlapping documents |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 2.076115942 | 2.014318872 | −0.061797 | −0.061497 |
| 1337 | 2.072498823 | 2.018766523 | −0.053732 | −0.053506 |

B3 scored better on 224 of 224 documents in both pairs. A paired bootstrap
of 10,000 document samples gave a 95% interval of [−0.056533, −0.050998]
for the seed-1337 difference. This measures sensitivity to the document
sample. Two seeds cannot establish variability across training runs.
The [original ablations](compute-multipliers.md) used the same validation
set for model selection. An unseen seed provides no independent test set.
Original-build B2 and B3 wall times were 146.368 and 111.848 s on seed
1337. A GPU regression test was finishing during B2 startup. The framework
comparison below uses separate serial runs with the fixes applied.

The patched seed-1337 pair scored 2.072452851 and 2.016403907 BPB in FP64.
B3 improved on 223 of 224 documents. Its advantage was 0.056049 BPB overall
and 0.055879 BPB when excluding the 16 overlapping documents. Correcting
the attention gradient changed both models' final weights.

## When did B0 reach B1 quality?

We replayed both seed-42 runs with a save every 64 steps. Each final export
matched its archived SHA-256. All 1,024 losses, gradient norms, learning
rates and token counts matched the respective traces. We scored all 16
saves per run offline, with four active B3 layers before step 410 and
eight thereafter. The target was 2.274526 BPB. The table uses the
published FP32 scorer. An independent FP64 pass over B0's final export
gave 2.274055575 BPB using byte-model BOS ID 256 and 961,928 labels.
B1 finished at 2.274526115 in FP64, a small regression of 0.000470540
BPB against B0. The byte-level speedup came with a measurable change
in the score on this seed.

| Step | B0 BPB | B0 wall s | B3 BPB | B3 wall s |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 3.044317634 | 441.557 | 2.339649180 | 27.644 |
| 320 | 2.905891954 | 568.253 | 2.296728653 | 32.295 |
| 384 | 2.782022546 | 681.366 | 2.267148870 | 37.194 |
| 512 | 2.638035107 | 951.153 | 2.202719428 | 53.688 |
| 768 | 2.474186067 | 1,444.520 | 2.113732142 | 91.467 |
| 960 | 2.322936135 | 1,796.986 | 2.034104045 | 116.942 |
| 1,024 | 2.274055685 | 1,916.123 | 2.014318866 | 126.711 |

The first hits on this grid were steps 1,024 and 384. Checkpoint publication
times include startup and previous saves. They exclude scoring, tokenizer
fitting and final export. Their ratio was 51.52× on a busy machine.
The published 44.44× divides a B0 endpoint including export by a B3
checkpoint time. Both ratios depend heavily on load, checkpoint frequency
and data representation. Even B0's identical trace took 1,916.544 s here
versus 1,049.367 s originally. B3 sees more bytes per step and starts at
half depth. These numbers cannot isolate a hardware speedup.

### Locating the crossings within each interval

We scored every update from 961 to 1,024 for B0 and from 321 to 384 for
B3. We reconstructed the intervals with one update per resume, keeping
the 1,024-step schedule fixed. Every loss, gradient norm, learning rate,
accuracy and counter matched the uninterrupted trace. The optimizer
checkpoints matched by SHA-256 at both ends of each interval.

We took the times below from the uninterrupted workers immediately
after the update, before writing that step's checkpoint. The archived
runs saved only at the end. The replays saved every 64 steps. Neither
column includes reconstruction, validation, final export or launcher
overhead.

| Model | First observed hit | Archived worker s | Replay worker s | Training positions | Training UTF-8 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 1,024 | 1,048.316 | 1,915.317 | 1,048,576 | 1,048,576 |
| B3 | 362 | 19.315 | 34.625 | 370,688 | 1,672,682 |
| B0 / B3 | 2.83× | 54.27× | 55.32× | 2.83× | 0.63× |

In FP64, B0 moved from 2.274704122 BPB at step 1,023 to 2.274055575
at step 1,024. B3 moved from 2.275336192 on step 361 to 2.274510504 on
step 362. Using the full FP64 B1 score gives the same crossing steps.
All 23 B3 scores from 362 through 384 stayed below target. Earlier
intervals were sampled every 64 steps, so we cannot exclude a transient
earlier dip there. The B3 hit used four layers and 59.5% more training
bytes. These are time-to-quality ratios on one M4 Max across different
recipes and implementations.

### Timer review

Both command-buffer commit sites in `src/apple` wait for completion and
check command status before reporting GPU durations. The replay, vocabulary,
Trellis and other profiling loops finish their batches before sampling
elapsed time. We traced all seven `scripts/bench_*.py` drivers to completed
processes, published checkpoints, synchronous native metrics or host reads
of MLX scores. We found no missing completion wait. In 10,240 native steps,
no reported GPU interval exceeded the enclosing step by more than 0.01 ms.
GPU duration alone misses substantial work. B0's GPU durations summed
to 700.506 s against 1,857.511 s inside the steps and 1,916.544 s overall.

## Synchronized framework comparison

Each recipe used the same initial weights, ordered inputs, targets, masks,
optimizer schedule and number of updates in all three engines. All runs
used batch 2, context 512, 1,024 updates, width 512, four 128-wide heads
and a 1,408-wide SwiGLU. The last training target in each window was EOS.

| Recipe | Vocabulary | Parameters | Training setup |
| --- | ---: | ---: | --- |
| B1 | 259 | 25,966,080 | Original byte baseline with Metal Turbo, seed 42 |
| B2 | 8,192 | 34,089,472 | Same eight-layer architecture at the larger vocabulary, seed 1337 |
| B3 | 8,192 | 34,097,664 | Block AttnRes, four layers through step 409, then eight, seed 1337 |

The original B1 cannot serve as a 34M control. We included both B1 and B2.
All runs used FP32 master parameters, half inputs to hidden projections,
Muon and AdamW, global clipping at 1, weight decay 0.01 and 64 warmup
steps. The WSD peak was 0.0005 for B1/B2 and 0.001 for B3. B3 used
three Polar Express iterations in place of five Newton–Schulz iterations.

The timer ran from process launch through final synchronization, saving
optimizer state and exporting weights. It excludes validation. Throughput
divides 1,048,576 positions by that wall time. Peak MiB is the training
process's Darwin lifetime maximum physical footprint, including host and
device allocations charged to that process. We ran each cell twice, in
series. The second round reversed the order of the nine runs. We finished
all independent scoring jobs before each timed round. Other CPU activity
varied substantially. B1 used the archived `4375b27` executable and
reproduced its export SHA-256. B2 and B3 used the patched `f465839`
build. Every Temper run in this comparison used one Metal submission
per update.

Each pair gives the first result followed by the reverse-order result.
Identical BPB values appear once. We reused an FP64 score only when the
entire safetensors export matched by SHA-256.

| Recipe | Engine | Wall s | Wall tok/s | Peak MiB | FP64 BPB |
| --- | --- | ---: | ---: | ---: | ---: |
| B1 | Temper Metal | 153.480 / 132.780 | 6,832.0 / 7,897.1 | 1,077.6 / 1,077.9 | 2.274526115 |
| B1 | PyTorch MPS | 186.228 / 146.145 | 5,630.6 / 7,174.9 | 2,849.4 / 2,847.8 | 2.275448475 / 2.275364175 |
| B1 | MLX | 190.167 / 167.921 | 5,514.0 / 6,244.5 | 2,143.4 / 2,288.6 | 2.274097167 / 2.275798031 |
| B2 | Temper Metal | 151.844 / 127.267 | 6,905.6 / 8,239.2 | 1,200.6 / 1,201.1 | 2.072452851 |
| B2 | PyTorch MPS | 161.774 / 142.014 | 6,481.7 / 7,383.6 | 2,969.7 / 2,960.0 | 2.072385267 / 2.072391346 |
| B2 | MLX | 171.140 / 182.664 | 6,127.0 / 5,740.5 | 2,341.7 / 2,435.5 | 2.072429013 / 2.072412805 |
| B3 | Temper Metal | 107.884 / 88.260 | 9,719.4 / 11,880.5 | 1,328.4 / 1,246.3 | 2.016403907 |
| B3 | PyTorch MPS | 123.035 / 123.045 | 8,522.6 / 8,521.9 | 3,979.1 / 3,981.3 | 2.018452487 / 2.017017739 |
| B3 | MLX | 140.899 / 135.387 | 7,442.0 / 7,745.0 | 2,544.9 / 2,550.7 | 2.018880548 / 2.018819186 |

The largest absolute BPB difference between the FP64 oracle and the
published scorer across all 18 runs was 1.13 × 10⁻⁷.
Temper's observed B3 throughput was 1.14–1.39× MPS and 1.31–1.53× MLX.
Using only the first run's 78.065 s inside Temper's steps would give
13,432 tok/s, 38% above the end-to-end rate. On B2, MPS had the lowest
BPB in both rounds by a small margin. The same Temper B1 model took
153.480 and 132.780 s versus 98.389 s in the original run. Two passes
on a shared host do not establish a general speed ranking.

B3 also beat B2 in both external implementations. MPS improved by
0.053933 and 0.055374 BPB across the two rounds. MLX improved by
0.053548 and 0.053594. Excluding the 16 documents with shared word
sequences left first-round gains of 0.053699 and 0.053334 respectively.

The comparison measures these implementations. MLX 0.33.0 used a compiled
step, fast attention, a 512 MiB cache limit, `eval` and `synchronize`.
PyTorch 2.16.0 used eager MPS with native causal attention, CPU fallback
disabled and `torch.mps.synchronize()` after each step. Both used batched
optimizer matrices, FP32 vocabulary loss and a fixed loss scale of 128.
Temper used an embedded Metal library and waited after each step.
It ingested JSONL and tokenized it. The external programs loaded equivalent
precomputed IDs and initial weights. Matrix rounding and reduction order
differ between implementations. The first loss agreed within 0.000025,
the first gradient norm within 0.0044% and every learning rate within
1.52 × 10⁻¹⁰. Similar initial statistics do not imply identical trajectories.

All three Temper repetitions reproduced the full optimizer and model
SHA-256 digests. All six external repeats produced different weights.
Their first loss differences appeared at steps 2–9. We compared the
decoded FP32 weights in FP64, dividing the norm of the difference by
the norm of the first model. For B3 this was 29.13% on MPS and 24.99%
on MLX. The largest same-step loss gap was 0.101736 nats per target on
MPS B3. Final B3 BPB changed by 0.001435 on MPS and 0.000061 on MLX.
The largest final BPB shift across repeats was 0.001701 on MLX B1.
These measurements apply to the two training programs tested. They do
not identify which operation introduced the first difference.

## Hostile shapes and gradients

We found three issues in the Metal paths.

1. **A constant softmax changed weights.** With one visible key, the output
   equals V and both Q and K derivatives must vanish. FlashAttention used
   different reduction orders for two equal dot products. With one token,
   four layers, zero decay and a 0.001 learning rate, the largest false
   gradient was only 4.90 × 10⁻⁸. Muon amplified it to a 0.00030408 weight
   change. 45,018 of 49,152 Q/K weights moved. The query kernel now computes
   the diagonal of the output dot products with the same matrix reduction
   as the value dot products. Zero Q/K weights moved after the fix.
2. **Masked padding changed precision.** A masked suffix triggered half
   GEMMs for a first-token loss that ran in FP32 alone. One depth query
   reached 1.710% relative gradient error. We now drop only the trailing
   zero-weight suffix before submission. The short and padded examples
   produce identical weights while preserving original position counts.
3. **The Qwen3.5 pullback differentiated the wrong gate.** It used the
   Qwen4 sigmoid derivative for a SiLU forward pass. On a real Qwen3.5-0.8B
   Q4 layer, input gradient error fell from 85.408% to 0.000130%.
   Decision prefill itself performs inference. Its fused three-way fork
   matched isolated outputs bitwise at lengths 7, 17, 63, 65 and 129.
   We differentiated isolated branches and summed prefix gradients once
   per branch, counting direct prefix output loss once. The helper now
   rejects a serial backward sweep on a fork. Fifteen directional central
   differences of the fused forward had 0.160% aggregate error against
   PyTorch autograd. This measures one recurrent layer.

The independent FP64 oracle used the same inputs, weights and supervision
as Metal. Each case compares the concatenated gradient by relative L2
with a 10⁻¹⁰ denominator floor. We also inspected individual tensors and
checked exact zeros separately. Values below are rounded up.

| Operator | Cases | Max relative L2 | Worst single tensor |
| --- | ---: | ---: | ---: |
| Dense, FP32 and mixed | 12 | 6.87 × 10⁻⁴ | 1.10 × 10⁻³ |
| Block AttnRes, FP32 | 24 | 7.10 × 10⁻⁷ | 2.31 × 10⁻⁵ |
| Block AttnRes, mixed | 24 | 7.98 × 10⁻⁴ | 2.84 × 10⁻³ |
| All weights zero | 12 | 0 | 0 |
| Packed control, independent KV per layer | 2 | 8.41 × 10⁻⁴ | 1.47 × 10⁻³ |
| CLA, groups 2 and 4 | 100 | 8.34 × 10⁻⁴ | 2.16 × 10⁻³ |
| YOCO | 50 | 9.40 × 10⁻⁴ | 2.94 × 10⁻³ |
| LCKV, one and two warmups | 100 | 1.24 × 10⁻³ | 2.49 × 10⁻³ |
| Sparse router, shared and routed experts | 18 | 2.29 × 10⁻⁷ | 5.34 × 10⁻⁷ |
| Cut cross-entropy | 36 | 1.66 × 10⁻⁶ | 1.66 × 10⁻⁶ |

Dense and sparse sweeps used T = 1, 7, 17, 63, 65 and 129. Block AttnRes
included fractional masks, first-only, last-only and empty supervision.
An empty update fails before submission. The underlying empty loss and
gradients were exactly zero. The sparse sweep used six routed experts,
one shared expert and k = 1, 2 and 6. Each KV variant ran the same six
lengths and four masks plus two packed documents in each precision.
The LCKV reference detached the warmup states. Cut cross-entropy
placed logits of 0, ±50 and ±80 across the 1,024-column boundary of a
1,031-token vocabulary. Its largest absolute discrepancy in the summed
loss was 0.000124 nats. The largest single-coordinate gradient discrepancy
across the mixed-precision runs was 0.05761 on LCKV.

### Process death and recovery

We killed a Metal worker immediately after its step-20 checkpoint.
It resumed at the depth transition in a 50-step, 5,285-token run.
Loss went from 6.2972765 to 0.28055272, rising on nine steps.
The peak gradient norm was 20.767004. All 30 subsequent losses, gradient
norms, learning rates, token counts and accuracies matched an uninterrupted
run exactly.
Both step-40 and step-50 optimizer checkpoints matched byte for byte.
The final model SHA-256 in both runs was
`2402ad456da6f9f21a99da562d1cc195d73c5eea1c8179b2fe12a415fba2dafb`.
This is same-build determinism. The reduction fix changes the trajectory
relative to the old build.

## Quantization

We found three failure modes and added regression tests.

* NaN and ±Inf survived in copied weights, norms, embeddings and biases.
  All 12 such cases published before the fix. The exporter now checks
  floating-point storage before copying it, including FP8 and FP64. All 15
  invalid fixtures, including three converted matrices, now fail.
* An FP16 Q8 scale underflowed to zero on 32 values from −10⁻⁶ to 10⁻⁶.
  The smallest positive stored scale preserved 32 distinct codes and reduced
  RMSE from 1.1754 × 10⁻⁶ to 1.8160 × 10⁻⁸.
* Finite BF16 scales could overflow the FP32 multiply before adding the bias.
  Two extreme groups produced infinity in an external loader. Both now fail
  before publication.

PyTorch reproduced all 5,760 decoded coefficients exactly across Q4 → Q8 →
E4M3 → signed Int4 → Q4. Requantization was lossy. With 32-wide FP16 grids,
the first Q4 conversion mapped 10,000 to 9,997.5791 and both adjacent ±0.001
values to 0.07897949. Int4 mapped both neighbors to zero. A zero tensor stayed
zero throughout. A constant −2.25 became −2.25073242 at E4M3. A 127-wide
unaligned matrix stayed in FP32 alongside eligible projections. A checkpoint
containing only an unaligned projection was rejected.

## Editing

A Qwen3.5-0.8B MLX Q4 layer-23 edit used a single forget row and one retain
canary. Independent PyTorch FP64 inference unpacked Q4 words and replayed all
24 blocks with the checkpoint's folded norms, causal convolution, gated
DeltaNet, rotary attention and tied output. Each row scored three targets
including the training terminator.

| NLL change in nats per target | Temper | PyTorch | Absolute difference |
| --- | ---: | ---: | ---: |
| Forget | +0.040074861 | +0.040074213 | 6.49 × 10⁻⁷ |
| Retain | −0.038541403 | −0.038541236 | 1.67 × 10⁻⁷ |

The forget increase exceeded both 0.01 and the control's 0.013049706.
Worst absolute retain drift was below 0.05. Two writers became FP32, four
scale and bias planes disappeared, and all 841 untouched tensors matched
byte for byte (621,880,000 bytes). This verifies a small numerical edit.
It provides no evidence of general capability removal.

All 24 invalid CLI cases preserved an existing output under `--force`,
including identical evidence, empty rows, excessive rank, invalid layer and
strength settings and independent failures of each gate. No CLI bypass was
observed. The final rename now rechecks measured scores and thresholds
and rejects missing or failed evidence. Users can change both thresholds.
The gate still requires positive forget loss growth above control.

## Offline distillation

An independent reader decoded the sequence masks and cache records. PyTorch
recomputed all 272 teacher support sets across both cache widths. The maximum
omitted log-sum-exp error was 5.70 × 10⁻⁷. The 134-label mixed batch included
four completion labels, a 129-label document and a single prompt prediction.

| Mean loss on that batch | Dense FP64 | FP64 top 64 plus one tail bin | Stored top 64 plus tail |
| --- | ---: | ---: | ---: |
| Forward KL | 0.277724806 | 0.185577331 | 0.185581930 |
| Reverse KL | 0.273995663 | 0.137858391 | 0.137860687 |
| Jensen–Shannon | 0.064347869 | 0.038078455 | 0.038079135 |

The tail preserves total omitted mass. Combining those outcomes discards
within-tail differences. Even a full-vocabulary cache rounds logits to FP16.

We removed the teacher from its original location, then ran 36 paired
CPU/Metal fits of three updates each. The grid crossed dense and LoRA,
top 64 and full vocabulary (259), three losses, and three input forms.
One case predicted a single token, one masked the prompt and the mixed
batch crossed the 128-row kernel limit. We compared the entire loss trace
and reloaded the dense weights and both adapter formats.

| Objective | Max CPU–Metal loss gap | Max weight gap | Max Metal logit gradient error vs FP64, relative L2 |
| --- | ---: | ---: | ---: |
| Forward KL | 3.75 × 10⁻⁷ | 1.32 × 10⁻⁶ | 2.84 × 10⁻⁶ |
| Reverse KL | 4.39 × 10⁻⁷ | 1.70 × 10⁻⁶ | 6.85 × 10⁻⁷ |
| Jensen–Shannon | 6.10 × 10⁻⁸ | 8.59 × 10⁻⁷ | 9.66 × 10⁻⁷ |

These are rounded-up bounds. The backends differed at the bit level.
The gradient column uses 72 separate autograd comparisons with supports
of 1, 64 and 259, including opposing logits of ±80.
We also differentiated all student projections in 48 end-to-end checks
using both backends and nonzero LoRA factors. The largest relative error
across a whole student was 1.46 × 10⁻⁶ and the worst individual factor
was within 2.13 × 10⁻⁶.
