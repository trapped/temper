# Temper research roadmap

Measure how much wall time and memory it takes to hit a held-out quality target. For language models, compare bits per byte (BPB) on identical scored bytes. For decisions, report calibration and loss. For control, measure closed-loop outcomes. Keep hardware, seeds, training data and evaluation budgets visible. Gains from different experiments cannot simply be multiplied.

**Status key** · **CLI** runs through Temper. **Reference** means an executable Blood implementation with a CPU test. **Projection** means a model of cost. **Planned** means the experiment or integration remains open. **Separate revision** identifies work measured outside this branch.

## 1. Tokenization

**Separate revision.** Byte-level BPE, SuperBPE and lossless evaluation landed at `58e7427`. Plain decoder training and export with fitted vocabularies followed at `2cc9187`. Read `docs/tokenization.md` and `docs/compute-multipliers.md` at `9598a35` for the matched comparisons. This branch descends from the earlier byte-model baseline.

With 8,192 entries on one FineWeb-Edu seed, final validation BPB was 6.70% worse at equal training bytes and 8.72% better at equal token count. The latter consumed 4.47× the text with 31.28% more parameters. **Next** — compare multiple seeds at fixed compute and include fitting time, model size and the first checkpoint to hit a predeclared BPB target.

## 2. Metal Turbo

**CLI here, separate pretraining results.** The [Blood-to-Metal compiler](../pkg/metal/README.md) and [resident adapter tape](../src/apple/resident.blood) are in this tree. The later single-tape dense pretrainer uses Apple9-class SIMD-group matrix (SGM) kernels, half or BF16 panels with FP32 accumulators, device optimizers and cut cross-entropy (CCE). See the B0/B1 receipt at `9598a35`.

That M4 Max pair went from 372 submissions to one per step and from 1,001 to 10,894 tokens/s. Peak memory grew by 246.734 MiB and BPB rose by 0.000470537. **Next** — rerun the [gradient gates](validation.md), full-step timings and peak memory after integrating new layers. Keep numerical fallback paths for unsupported shapes.

### Colab GPUs and TPUs

**Reference and projection.** The [Colab guide](colab.md) pairs G4, A100 and L4 with PyTorch and v6e-1 and v5e-1 with JAX. Local tests cover both notebook training loops, restart and export, Blood's CUDA and PJRT ABI checks, NVRTC compilation and StableHLO forward and gradient graphs. **Next** — measure live accelerator memory, throughput, Drive recovery and compute units per run. Native accelerator dispatch from the trainer remains open.

## 3. Pretraining architecture and optimization

**CLI.** [Dense pretraining](../examples/pretrain.yaml) uses [Muon](../src/train/muon.blood) for matrix weights and AdamW for other parameters. [Sequence packing](../src/train/packing.blood) isolates documents.

**Planned ablations.** Establish single-change wins before combining them.

| Candidate | Experiment | Cost to include |
| --- | --- | --- |
| [modded-nanogpt record #92](https://github.com/KellerJordan/modded-nanogpt/pull/360) | Separately test early sampled softmax, hashed n-gram features and optimizer changes | Full-vocabulary evaluation, embedding storage and update time |
| [AttnRes](https://arxiv.org/abs/2603.15031) | Attend across block outputs | Retained states and backward bandwidth |
| [Engram](https://arxiv.org/abs/2601.07372) | Add conditional memory lookups | Table size, collision rate and lookup latency |
| [Multi-token prediction (MTP)](https://arxiv.org/abs/2404.19737) | Predict multiple future offsets | Extra head work and document-boundary masking |
| [RHO-1](https://arxiv.org/abs/2404.07965) | Select labels by excess loss | Reference scoring, discarded bytes and selection bias |

## 4. One-device sparse pretraining

**Reference and projection.** The [30B-A3B planner](single-node-30b.md) models 30,485,198,848 total and 3,306,108,928 active parameters. Its CLI path is plan-only. Small tests cover top-k plus shared experts, bias balancing, 8-bit AdamW and Muon states, Int4 and E4M3 QAT, ReLoRA resets and Ouro-style shared-depth recurrence. Two-slab `F_NOCACHE` streaming has CPU parity and measured SSD receipts.

**Measured.** The [Metal sparse training sweep](metal-ablation-results.md#sparse-moe-streaming) updated six top-2 plus shared-expert layers through two aligned slots. A killed writer and retry reproduced the entire checkpoint byte for byte. Next, measure larger layers and reduce the write cost of cleared gradient slots.

## 5. Post-training

**CLI and reference.** [Training](training.md) covers decoder adapters, preference losses and verifier-driven rollouts. [Distillation](posttrain-multipliers.md) supports a live teacher or offline CPU or Metal training from an NVMe top-k and tail cache. The Blood API also supports hidden targets. [Checkpoint conversion](usage.md#quantize-a-checkpoint) covers MLX Q4/Q8, FP8 and block Int4. Policy objectives include DAPO dynamic sampling, SAPO, GSPO, CISPO, IPO probability masks, IcePop ratio masks and label-free TTRL.

**Measured.** [Cached top-64 training](metal-ablation-results.md#cached-distillation) ran 22.14× faster per warmed step on Metal than CPU. The dense teacher comparison separates numerical error from the information lost inside the tail. Next, include teacher generation cost, verifier accuracy and rejected group counts in policy comparisons. Test asynchronous lag against real transport.

## 6. Prefill-only decisions

**Reference.** [Shared-state decisions](decision-models.md) pack choice, binary and ordered score questions into one pass. Tests cover two-way isolation, full gradient parity, scalar temperature fitting, Brier score and ECE. Eight questions shared the prefix work exactly eight ways. The measured whole-training-call ratio was 6.63× on M1.

**Measured.** [Frozen Qwen3.5-0.8B on M4 Max](metal-ablation-results.md#pretrained-decisions) scored three uneven branches in one GPU submission, 2.23× faster than separate calls. Temperature scaling improved Brier score and ECE for department and recommendation but worsened both for ordered stars. The single-question decision recipe remains unchanged.

## 7. Continuous control

**Reference.** [Numeric state control](control-models.md) covers a sensor MLP, fixed KV and short-convolution history, factored policy and value heads, PPO, DAgger and PFSP. The student drives a deterministic synthetic plant. Held-out tracking and label quality improved in that fixture.

**Stress results.** A frozen policy ran against three plants with 0, 1, 2 and 4 ticks of sensor delay. The 49,152 measured M1 ticks allocated nothing on the hot path. Nominal tracking MSE increased from 0.1125 to 0.8498 at four ticks. Next, evaluate delay-aware training and a larger simulator.

## 8. Distributed training and verification

**CLI and reference.** [Synchronous workers](distributed.md) support weighted reduction and rollout dispatch. [DiLoCo and TOPLOC](prime-intellect-diloco.md) add compressed outer updates, independent quorum windows and approximate activation checks in process. Four simulated islands exchanged 89.37× fewer application bytes than the FP32 ring payload estimate. Real network speed and fault recovery remain unmeasured.

**Ultra-sparse MoE lesson.** [Prime Intellect reports](https://www.primeintellect.ai/pretraining) 87B total and 3.6B active parameters per token for INTELLECT-5-mini. Track active compute separately from total weight storage, expert imbalance and bytes moved. No checkpoint support or matching training result is implied.

**Planned** — integrate multi-node fragment transport, authenticated membership, replayable checkpoints and measured failure recovery. In a separate CUDA backend, test Blackwell [NVFP4](https://developer.nvidia.com/nvfp4) kernels against high-precision gradients and matched-quality runs. The current Int4 storage and simulated QAT tests provide no NVFP4 performance evidence.

## 9. KV cache compression and cross-layer / last-layer KV

**Measured.** The [matched-compute FineWeb-Edu runs](metal-ablation-results.md#cross-layer-kv) scored 2.110793 BPB without sharing, 2.095861 and 2.089437 with adjacent-layer [CLA](https://arxiv.org/abs/2405.12981), 2.085646 with midpoint [YOCO](https://arxiv.org/abs/2405.05254), and 2.198363 and 2.218159 with last-layer [LCKV](https://arxiv.org/abs/2405.10637).

**Reference.** [CPU cache operations](../src/engine/kv_compress.blood) cover grouped E2M1 storage with E4M3 scales, bounded sliding-window replay, pre-RoPE key scoring with [TriAttention](https://arxiv.org/abs/2604.04921), joint cross-layer SVD with [xKV](https://arxiv.org/abs/2503.18893) and a shared [CLSA](https://arxiv.org/abs/2606.06467) routing index. Sparse decode reads only the selected rows. Standard CLI generation still uses its existing cache.

**[CPU measurements](../src/engine/kv_compress_tests.blood).** A key or value row of width `d` uses `9 ceil(d/16)` payload bytes. On 96 tiny-decoder tokens, keys and values together used 36 B/token versus 96 B/token in FP16. Reconstruction SNR was 20.92 dB and 20.82 dB respectively. Sliding replay matched persistent attention over 512 ticks. It reprojects up to `W−1` prior hidden inputs per tick, which can cost more memory than KV with grouped queries. A synthetic four-layer rank-two cache used 3,584 bytes of FP32 factors versus 49,152 dense FP16 bytes, excluding SVD workspace. Real savings depend on rank.

The training runs and CPU cache tests measure different paths. Neither measures [CSA2 with FP4](https://arxiv.org/abs/2609.19969) decode throughput on a deployed model.

## 10. Weight-space editing: abliteration, thinkingless, and surgical capability removal

**CLI.** [Weight-space editing](editing.md) projects residual writers against measured contrast directions. Reasoning suppression includes an orthogonal control matched by update norm. Targeted edits protect a retain subspace and must pass both target and retain checks on reloaded checkpoints before publication.

**Next** — measure behavior on independent held-out tasks and track collateral regressions across layers and ranks.
