# Temper research roadmap

Measure wall time, memory and quality on the same task. The B0–B3 final evaluations and cross-layer KV ablations report bits per byte (BPB) on the same 961,928 held-out FineWeb-Edu text bytes. Decision tests report calibration. Control tests report closed-loop tracking error. Results below identify the device and workload because speedups from different experiments cannot simply be multiplied.

**CLI** identifies a command you can run. **Reference** identifies a tested Blood API or experimental path. **Projection** identifies a cost model. **Open pending cloud hardware** applies to the two live accelerator checks in section 2.

## 1. Tokenization

**CLI.** [Byte BPE and SuperBPE](tokenization.md#local-matched-vocabulary-results) encode and decode losslessly. On M1 CPU, the 8,192-entry SuperBPE tokenizer reduced a held-out technical corpus from 1,074,158 to 769,893 tokens (28.33%). At 16,384 entries the reduction was 33.69%.

**M4 Max.** [B2 at 8,192 entries](compute-multipliers.md#final-exports-at-step-1024) took 4.072 s to fit on training data alone. At 1,048,576 training bytes, B2 finished in 78.076840 s at 2.426897023 BPB, 6.70% worse than B1. At 1,048,576 training tokens, it finished in 113.221800 s at 2.076115931 BPB, 8.72% better. The latter run saw 4,691,881 text bytes and used 8,123,392 more embedding and output parameters (+31.28%). Training times exclude fitting and scoring.

## 2. Metal Turbo

**CLI.** [Dense pretraining](compute-multipliers.md#m4-max-byte-level-results) uses the [Blood-to-Metal compiler](../pkg/metal/README.md), resident weights, mixed-precision matrix products, FP32 accumulation and device optimizers. The matched M4 Max byte-level runs used the same 1,024 updates.

| Run | Wall s | Tokens/s | Submissions/step | Peak MiB | Validation BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 1,049.367064 | 1,001.138 | 372 | 831.626 | 2.274055685 |
| B1 | 98.389435 | 10,893.730 | 1 | 1,078.361 | 2.274526222 |

B1 ran 10.6654× faster by wall time. Peak footprint rose 246.734 MiB and BPB regressed by 0.000470537. [Cut cross-entropy](compute-multipliers.md#precision-and-coverage) at 64 rows and 32,768 classes used 480,512 bytes against 8,388,608 bytes for dense FP32 logits (17.46×), with maximum loss error 1.114e−5.

### Cloud accelerators

[Local checks](colab.md#local-evidence) covered both notebook loops, recovery, checkpoint interchange, CUDA and PJRT interfaces, 13 compiled PTX entries per architecture and eight StableHLO modules on CPU XLA. Both CPU notebooks reduced training NLL from 5.55979 to 1.17369 in 16 steps.

**Open pending cloud hardware**

- Live Colab G4, A100 and v6e-1 runs to measure throughput, accelerator memory, Drive recovery, cost and held-out quality.
- Live Blackwell [NVFP4](https://developer.nvidia.com/nvfp4) GPU kernels with gradient checks and matched-quality timings. CPU FP4 cache storage, Int4 quantization and simulated QAT provide no NVFP4 kernel measurements.

## 3. Pretraining architecture and optimization

**CLI.** [Packed pretraining](../examples/pretrain.yaml) uses [Muon and AdamW](../src/train/muon.blood). The [54-run screen](compute-multipliers.md#b3-ablations-and-numerical-checks) used a training-only selection split. B3 kept [Block AttnRes](https://arxiv.org/abs/2603.15031), three minimax polar iterations, four-to-eight-layer depth stacking and a 0.001 WSD peak. The screen also measured gated attention, hashed memory, two-token prediction, RHO-1 and sampled softmax. The linked tables report every inclusion and exclusion.

**M4 Max.** [Paired B2 and B3](compute-multipliers.md#same-update-and-token-budgets) used identical windows, 1,024 updates and 1,048,576 labels. B3 improved 2.076115930845 to 2.014318865718 BPB and reduced wall time from 112.478988 to 86.633112 s (1.298337×). Peak memory grew by 128.109 MiB. On a separate 64-step checkpoint grid, B3 first reached B1 quality at step 384 in 23.614662 s and B2 quality at step 896 in 79.888677 s. The [44.437098× ratio](compute-multipliers.md#cumulative-wall-time-to-b1-quality) compares B0's full endpoint with B3's observed B1 crossing. B0 had no intermediate probes.

**Follow-up for single-machine 1B–30B recipes.** Test [Rootstock-1B’s optimizer split](https://arxiv.org/html/2612.45579v1) in dense pretraining. Keep Muon on hidden matrices and use blockwise 8-bit AdamW for embeddings, norms and other non-Muon parameters. Two FP32 moments cost eight bytes per parameter. Two 8-bit moments cost two before scales. Target a greater than 2× reduction in AdamW state including metadata, report total optimizer memory separately and compare held-out BPB, spikes and resume fidelity.

## 4. One-device sparse pretraining

**Projection.** The [30B-A3B CLI profile](single-node-30b.md) is **plan-only**. Its 30,485,198,848 total and 3,306,108,928 active parameters are design counts. Track total storage, active compute, routing imbalance and bytes moved separately.

**M4 Max Metal reference.** The [7.68M-parameter synthetic sweep](metal-ablation-results.md#sparse-moe-streaming) trained six layers with top-2 routing, one shared expert per layer, AdamW8 and Muon8. Each step routed all 6,144 assignments, used two 12 MiB slabs, submitted 12 command buffers and peaked at 14,364,160 scratch bytes excluding the slabs. Maximum load divided by mean load fell from 1.468750 to 1.359375. Step two took 168.148 ms in the published pair and 185.946 ms in a repeat. Each update read 151,027,712 and wrote 75,513,856 logical file bytes. After a mid-sweep kill the retry matched every checkpoint byte, including optimizer state.

**SSD measurements.** The [1 GiB `F_NOCACHE` test](single-node-30b.md#m1-internal-ssd-measurements) compares two streamed slots with 128 retained slots. Rates are median decimal GB/s. The verified update includes reading, editing, hashing and publication. These short storage tests exclude optimizer work.

| Device | Raw read | Raw write | Verified update | Streamed peak RSS, B | Retained peak RSS, B |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 3.114004 | 3.149089 | 1.131271 | 24,592,384 | 1,087,324,160 |
| M4 Max (`ac597de`) | 5.434705 | 1.695010 | 1.178175 | 24,805,376 | 1,087,553,536 |

## 5. Post-training

**CLI.** [Training](training.md) supports adapters, preferences and verifier-driven rollouts. [Quantization](usage.md#quantize-a-checkpoint) covers MLX Q4/Q8, FP8 and block Int4. [Distillation](posttrain-multipliers.md) can use live teacher scores or an offline top-k cache. The student can run on CPU or Metal after the teacher exits.

**M4 Max.** [B3 teacher to B2 student](metal-ablation-results.md#cached-distillation) took 1.636 s to cache 256 targets at top 64 plus one tail bin. Median replay time for steps 2–10 fell from 2,894.274 ms on CPU to 130.710 ms on Metal (22.14×). The largest CPU/Metal loss difference was 3.89e−8. The dense marginal KL was 0.124968285 versus 0.266330470 for the full vocabulary. The tail preserves total mass and loses the within-tail preferences. With Q4 Qwen3.5-2B and 0.8B, the two warmed steps averaged 7,702.154 and 442.355 ms (17.41×). Both devices reduced first-batch KL from 0.711181 to 0.254011.

**Policy checks.** [M1 CPU tests](posttrain-multipliers.md#m1-measurements) produced 15,408 finite coefficients across 7,704 cases. M4 Max Metal exercised dynamic DAPO, SAPO, GSPO, CISPO, IPO, IcePop and label-free TTRL. The default GRPO control reproduced token and adapter hashes. These checks cover numerical stability and replay, with no claim about answer quality.

**RLVR follow-up.** Before training, lock the SFT baseline, evaluation cadence, held-out examples and regression limits for tool use, reading comprehension, supervised loss and paired coding scores. Stop on drift and restore the last checkpoint that passed every gate, falling back to SFT if necessary. In [Rootstock-1B §5.2](https://arxiv.org/html/2612.45579v1#S5.SS2), single-task training began collapsing around step 180 and stopped at 247. A six-task pilot passed the preset gates at step 50 and raised agent success from 81.0% to 88.9%. In a longer run tool quality fell at step 50, well before the KL stop at 165.

### Model-agnostic post-training experiments

- **Backprop-free verifier training.** Test zeroth-order evolution strategies (ES) with paired positive and negative weight perturbations. Use the difference in verifier rewards to update the policy. Compare held-out pass rates, rollout cost and peak memory with gradient-based training at equal verifier budgets.
- **Pre-speech groundedness diagnostic.** Before emitting the first answer token, measure attention variance over evidence spans on the [highest-scoring spectral layers](usage.md#protect-high-energy-high-rank-attention-layers) selected automatically for each decoder. Compare the coefficient of variation (C_V) and Jensen–Shannon divergence (JSD) across heads as predictors of unsupported answers. Validate on held-out grounded and ungrounded examples across architectures.

### Recurrent depth for dense and MoE models

**Follow-up.** Test [ReDAPT v1](https://arxiv.org/html/2612.44397v1) on post-trained reasoning models. Keep the first and last ⌊L/4⌋ layers as the prelude and coda. Split the middle layers into two blocks and run this shared core three times. LoopRes uses pass-specific residual vectors φₛ to mix the prelude with earlier outputs. The coda reads the prelude and passes two and three. Sharing adds almost no weight memory. Measure the extra computation and KV cache separately.

1. Start with supervised fine-tuning through all three passes. Track the third-to-first activation ratio A₃/A₁ on fixed prefixes and aim for a value above 1.0. The paper reports collapse when starting on-policy distillation immediately after conversion.
2. Run direct on-policy distillation (DOPD). Score the student's top 16 tokens on its own prefixes with a base/reasoning teacher pair. Tilt the student probabilities by the exponential of half the reasoning-minus-base log probability, leave the tail bin untilted and renormalize. Refresh trajectories and targets every 200 updates.

## 6. Prefill-only decisions

**Reference.** [Eight questions over a shared prefix](decision-models.md#m1-cpu-measurements) gave 6.85× prediction and 6.63× forward/backward speedups on M1 CPU. The largest absolute gradient difference was 2.78e−16. Existing single-question `temper train --recipe decision` produced byte-identical adapters against `724e275` in a three-step CPU check.

**M4 Max Metal.** [Frozen Q4 Qwen3.5-0.8B](metal-ablation-results.md#pretrained-decisions) shared one causal prefill across 49/23/41-token branches. Median latency fell from 90.717646 to 40.712480 ms (2.228×) across 24 pairs. Submissions fell from three to one and peak scratch rose from 23,839,256 to 37,402,132 bytes. Six directed perturbations left sibling logits unchanged.

The calibration and evaluation sets contained 256 and 512 reviews from disjoint products. Fitting one temperature per task improved Brier score and expected calibration error (ECE) on two tasks and worsened both on ordered stars.

| Question | Correct | Brier before → fitted | ECE before → fitted |
| --- | ---: | ---: | ---: |
| Department, six choices | 368/512 | 0.379460 → 0.374207 | 0.062495 → 0.044154 |
| Recommendation, binary | 272/512 | 0.613898 → 0.491227 | 0.242430 → 0.076730 |
| Stars, five ordered levels | 228/512 | 0.624803 → 0.625893 | 0.095825 → 0.116487 |

## 7. Continuous control

**CPU reference.** The [numeric controller](control-models.md) combines a sensor MLP, bounded KV and convolution history, factored policy and value heads, PPO, DAgger and PFSP. On held-out student trajectories, mean squared residual fell from 2.030304 to 0.095904. The 586-tick ring and 320-tick delayed replay both matched their independent controls exactly.

**M1 and M4 Max.** The same frozen policy drove [three synthetic plants](control-models.md#delayed-sensors-and-unseen-dynamics) at four sensor delays. Each machine recorded zero hot-path allocations across 49,152 ticks. Delays of 0, 1, 2 and 4 ticks raised nominal tracking MSE from 0.1125 through 0.2481 and 0.4401 to 0.8498. Nominal p99 latency at zero and four ticks was 1,250/1,250 ns on M1 and 875/834 ns on M4 Max. The timer excludes simulation and sorting.

## 8. Distributed training and verification

**CLI.** [Synchronous workers](distributed.md) reduce weighted gradients and dispatch rollouts. [`temper worker diloco NODE.json`](../src/dist/diloco.md) runs CPU islands and a coordinator with per-island authentication, compressed outer updates, TOPLOC checks and a durable journal. Use encrypted tunnels between hosts.

**TCP recovery.** The [three-island loopback test](../src/dist/di_live_tests.blood) killed an island after acknowledgement and restarted it after the next round. Quorums of 3/2/3 contributed eight verified updates and nine deliveries. Weights, momentum and cursors matched an independent replay of 512 local steps. Poll counts vary. The comparison uses a 31,457,280-byte analytical FP32 ring with the same participation.

| CPU | Connections | Received B | Sent B | Total TCP payload B | Ring bytes / measured bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 55 | 128,423 | 138,388 | 266,811 | 117.90× |
| M4 Max | 54 | 127,937 | 138,077 | 266,014 | 118.25× |

The [four-island in-process test](prime-intellect-diloco.md) separately measured 563,168 INT8 bytes against a 50,331,648-byte ring estimate (89.37×). A TOPLOC digest for 32 × 4,096 FP32 activations occupied 408 bytes. It checks probe consistency only. **WAN throughput and latency are unmeasured.**

## 9. KV cache compression and cross-layer / last-layer KV

**M4 Max Metal training reference.** [Matched-compute ablations](metal-ablation-results.md#cross-layer-kv) rounded to the nearest update for 483.818 trillion contraction FLOPs. Each method therefore saw a different token count. All six scored the same 218,130 validation tokens at seed 42. The byte column measures logical retained FP32 capacity per token at context 512. Wall time excludes validation.

| Method | Updates | Validation BPB | KV B/token | Train s | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unshared | 880 | 2.110793 | 32,768 | 86.767 | 10,385.6 |
| [CLA](https://arxiv.org/abs/2405.12981) g=2 | 959 | 2.095861 | 16,384 | 87.207 | 11,260.8 |
| CLA g=4 | 1,003 | 2.089437 | 8,192 | 96.576 | 10,634.8 |
| [YOCO](https://arxiv.org/abs/2405.05254) SWA | 948 | 2.085646 | 8,192 | 98.147 | 9,890.8 |
| [LCKV](https://arxiv.org/abs/2405.10637) m=1 | 748 | 2.198363 | 4,096 | 101.817 | 7,522.9 |
| LCKV m=2 | 701 | 2.218159 | 4,096 | 100.499 | 7,142.6 |

YOCO had the lowest BPB. CLA g=2 had the highest throughput. LCKV minimized retained KV and worsened BPB. Across 492 independent gradient probes, maximum relative error was 2.716e−8 on CPU, 1.243e−6 on FP32 Metal and 0.001663 on mixed Metal.

**M1 and M4 Max CPU reference.** [Inference tests](../src/engine/kv_compress_tests.blood) cover grouped E2M1 storage with E4M3 scales, [TriAttention](https://arxiv.org/abs/2604.04921) pre-RoPE scoring and shared [CLSA](https://arxiv.org/abs/2606.06467) routes. On 96 tiny-decoder tokens, keys and values together used 36 B/token versus 96 in FP16. Key/value SNR was 20.92/20.82 dB. Sliding replay matched all 512 ticks exactly. A synthetic four-layer rank-two [xKV](https://arxiv.org/abs/2503.18893) cache used 3,584 bytes of FP32 factors versus 49,152 dense FP16 bytes, excluding SVD workspace. Standard CLI generation retains its existing cache. These tests establish no deployed [CSA2 and FP4](https://arxiv.org/abs/2609.19969) decode speedup.

**FP4 limits.** The [CPU codec](../src/engine/kv_compress.blood) uses nine bytes per group of up to 16 scalars and pads the last group of each row. Its largest magnitude is 6 × 448 = 2,688. In a 17-value test with one 10,000 and sixteen 0.001 values, the outlier saturated, the next 15 values rounded to zero, and the final value in its own group reconstructed as 0.0009765625. SNR on that row was 2.72 dB. Small padded rows can use more bytes than FP16.

### Elastic GPU memory for MoE inference

**Follow-up.** [ReFrame](https://arxiv.org/abs/2612.41967) shares a pool of typed GPU memory frames between routed expert weights and KV cache blocks. On Qwen3-235B-A22B the authors report 2.75× versus vLLM 0.29 and 2.94× versus SGLang 0.5.17. Test whether lending idle frames to the KV cache improves concurrent decoding on a single device. Measure expert reload traffic, cache evictions and tail latency at the same context length and request mix.

## 10. Weight-space editing: abliteration, thinkingless, and surgical capability removal

**CLI.** [`temper edit`](editing.md) projects residual writers, constructs a matched orthogonal control for `thinkingless` and protects a retain subspace for `lobotomize`. Publication of a targeted edit requires a positive target NLL increase of at least 0.01 nats by default, a larger increase than the control, and at most 0.05 nats of absolute drift on every retain row. Both candidates are reloaded before the checks.

**M1 and M4 Max CPU checks.** The [tiny fixtures](../src/edit/edit_tests.blood) cover rank-two projection, Q4 controls and rollback when either gate fails. On the merged M4 Max build the Q4 primary/control update norms were 1.255316592 and 1.255316591, with absolute cosine 2.963e−9. The targeted edit raised forget NLL by 0.170403117 versus 0.020435795 for the control. Worst retain drift was 0.005816972. Those examples also supplied the directions. The results verify the gates and give no evidence of general capability removal.

**CLI.** [`temper edit prune`](editing.md#pruning-routed-experts) implements [PURGE](https://arxiv.org/abs/2612.50731). It fits a joint deletion mask from teacher-forced MoE inputs and refines it by rerouting after each swap. The exporter copies surviving expert records and quantization planes directly. Compare held-out reconstruction against frequency and REAP at the same budget with `--retain`.

## 11. Speculative draft model training

**CLI.** In the [speculative workflow](speculative-drafts.md), `temper draft cache` streams frozen target taps and top-k logits plus the omitted logsumexp to NVMe. `temper draft train` needs only the cache. `temper draft eval` checks each greedy token against a separate target-only run. Eagle unrolls predicted features, DFlash predicts a masked block in parallel and standalone exports a causal Qwen3.5 decoder. Across all three architectures and three losses, [independent CPU central differences](../scripts/verify_draft.py) checked 31,542 scalars in 180 tensors. Maximum per-tensor relative L2 errors were 4.857e−7 for Eagle, 2.754e−6 for DFlash and 8.521e−6 for standalone.

**M4 Max Metal.** Two-layer Eagle trained against Q4 Qwen3.5-0.8B for 192 updates in 59.868 s. Draft weights were 10.325% of target file bytes. On 12 disjoint prompts with lookahead four, τ counts accepted draft tokens per verification and excludes target seeds, corrections and bonuses.

| Updates | Accepted / verifies | τ | Greedy match | Speculative s | Target-only s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 / 370 | 0.008108 | 384/384 | 22.360751 | 7.163350 |
| 192 | 80 / 294 | 0.272109 | 384/384 | 18.286675 | 7.242826 |

After training, the four positions accepted 62/294, 15/61, 2/14 and 1/2 proposals among blocks that reached each position. Both runs matched the independent target decoder token for token. **Speculation remained slower at 192 updates.** The standalone export loaded with Temper, MLX-LM and Inferrax `decode` and passed Temper quantization verification. [Inferrax 0.1.1 `batch --draft`](speculative-drafts.md#loader-compatibility) requires a DFlash2 companion or supported MTP format and rejects generic standalone drafts. Temper verifies all three formats locally.
