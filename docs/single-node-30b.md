# Planning a 30B-A3B training run on one device

**The 8,192-token design uses 39.578 GiB with Int4 routed experts or 78.390 GiB with BF16 routed experts, before reserves.** Both keep the shared expert, attention, embeddings, router, norms and rank-8 factors trainable. Full updates to every expert require a separate backing store.

These are sums of specified tensor buffers. Temper implements the math as [CPU reference units](#cpu-reference-checks) and exposes a planning-only profile. The [NVMe store and streamed AdamW8 update](#aligned-nvme-streaming) have CPU tests. A separate [7.68M-parameter Metal sweep](metal-ablation-results.md#sparse-moe-streaming) exercises routed and shared experts with two optimizer slabs. The 30B profile has no measured training run.

## Reproduce the plan

```sh
make build
.build/temper train -f examples/pretrain-moe.yaml --plan
for t in 2048 4096 8192; do
  .build/temper train -f examples/pretrain-moe.yaml --max-length "$t" --plan --json |
    jq '.data.moe'
done
```

The [example](../examples/pretrain-moe.yaml) uses `model_dir: builtin:moe-30b-a3b`. The example documents supply a schedule only. Memory and FLOPs assume a full `batch_size × max_length` microbatch. Accumulation processes microbatches serially. No weights are downloaded or allocated. An attempt to start a run fails before creating a checkpoint.

To change the design, copy `.data.moe.profile` into a directory as `config.json` and pass that directory with `--model-dir`. Only `model_type` is required. Other fields default to the preset. For example, this shares 24 physical layers across two passes and adds two scalar gates.

```json
{
  "model_type": "temper_moe",
  "num_hidden_layers": 24,
  "loop_count": 2,
  "loop_gates": true,
  "optimizer_block_size": 256,
  "qat_group_size": 64
}
```

## Where the parameters go

This Qwen-class design uses 48 physical blocks, width 2,048, 32 query and 4 KV heads of width 128, vocabulary 151,936 and tied input/output weights. Each token visits eight of 128 routed SwiGLUs, width 768 each, plus one shared SwiGLU of width 896. The shared width and tying are explicit design choices. This profile describes no particular published checkpoint.

| Component | All parameters | Used per token |
| --- | ---: | ---: |
| Routed gate, up and down | 28,991,029,248 | 1,811,939,328 |
| Shared gate, up and down | 264,241,152 | 264,241,152 |
| Q, K, V and output | 905,969,664 | 905,969,664 |
| Router | 12,582,912 | 12,582,912 |
| RMS and Q/K norms | 210,944 | 210,944 |
| Tied vocabulary | 311,164,928 | 311,164,928 |
| **Base** | **30,485,198,848** | **3,306,108,928** |

Each routed projection gets its own rank-8 pair. This adds `48 × 128 × 3 × 8 × (2048 + 768) = 415,236,096` factor parameters. The resident ReLoRA variants optimize 1,909,405,696 parameters. All experts occupy storage even when a token visits only eight.

## Byte ledger

Let `P = 30,485,198,848`. Full AdamW needs **487,763,181,568 bytes (454.265 GiB)** before activations in either of the first two layouts.

| Whole-model layout | Forward weights | Master | Gradients | Moments | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 AdamW | 4P | included | 4P | 8P | 16P |
| Mixed AdamW | 2P | 4P | 2P | 8P | 16P |
| Mixed with FP32 gradients | 2P | 4P | 4P | 8P | 18P |

The often-quoted **244 GB** is `8P = 243,881,590,784` bytes. That covers either the two FP32 moments alone or the BF16 weights, FP32 master and BF16 gradients before adding moments. Packing both moments for the full model reduces that component to 61,923,060,544 bytes. A resident full FP32 master alone would still require 121,940,795,392 bytes.

For a tensor of `n` elements, a blockwise moment takes `n + 4 × ceil(n / block)` bytes. AdamW uses two, Muon uses one and NorMuon adds four bytes per output row. At 1,048,576 elements the two moments shrink from 8,388,608 bytes to 2,129,920 at block 256 (3.938×), or 2,228,224 at block 64 (3.765×). Each Int4 routed tensor uses `ceil(n / 2) + 4 × ceil(n / group)` bytes. The planner rounds every tensor independently.

| Payload in bytes at 8,192 tokens | Int4 ReLoRA | BF16 ReLoRA | Int4 full, streamed |
| --- | ---: | ---: | ---: |
| Routed bases | 16,307,453,952 | 57,982,058,496 | 16,307,453,952 |
| BF16 trainable views | 3,818,811,392 | 3,818,811,392 | 2,988,339,200 |
| FP32 masters | 7,637,622,784 | 7,637,622,784 | 5,976,678,400 |
| FP32 accumulated gradients | 7,637,622,784 | 7,637,622,784 | 5,976,678,400 |
| AdamW8 states including scales | 3,878,480,704 | 3,878,480,704 | 3,035,032,384 |
| Two streaming slots | 0 | 0 | 94,666,752 |
| Workspace | 3,216,052,740 | 3,216,052,740 | 3,216,052,740 |
| **Resident tensor bytes** | **42,496,044,356** | **84,170,648,900** | **37,594,901,828** |

The ReLoRA rows freeze routed bases between merges. A merge computes the update in FP32, one expert at a time, then the proposed storage layout casts or requantizes the result. Small updates can disappear at that last step. The exact merge check below applies before storage conversion. Full QAT uses an FP32 master, whose location matters for the memory budget.

**Full updates with streaming** keep routed FP32 masters, accumulated gradients and packed moments outside device memory. That requires another **290,816,262,144 bytes**. A full sweep with one visit per expert and global gradient clipping transfers 581,632,524,288 bytes per update. Each extra accumulated microbatch or repeated visit adds a gradient read and write. At a hypothetical 10 GB/s that first sweep alone takes at least 58.16 seconds, before contention. On a unified-memory Mac, host RAM shares the device budget. This layout would need separate storage such as disk, with substantial bandwidth and endurance costs.

### Device envelopes

The planner compares against conservative decimal capacities of 96 GB (89.407 GiB) for the RTX 6000 Blackwell and 128 GB (119.209 GiB) for the Mac. It adds 8 GiB for GPU overhead or 16 GiB for macOS and unified-memory overhead. Those allowances cover unmodeled costs such as allocator alignment, driver allocations and the rest of the system. Actual high-water marks and available memory need measurement.

| Tokens | Workspace GiB | Int4 ReLoRA GiB | BF16 ReLoRA GiB | Streamed GiB | BF16 with GPU reserve | BF16 with Mac reserve |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.808 | 37.390 | 76.203 | 32.825 | 84.203 | 92.203 |
| 4,096 | 1.537 | 38.119 | 76.932 | 33.555 | 84.932 | 92.932 |
| 8,192 | 2.995 | 39.578 | 78.390 | 35.013 | 86.390 | 94.390 |

Every resident column includes the workspace once. At 8,192 tokens, the largest design leaves 3,239,416,508 bytes of GPU headroom after the reserve. Increase the rank to 64 and that BF16 layout exceeds both budgets.

The workspace is an explicit reusable arena. For the preset at 8,192 tokens it contains the following buffers.

| Buffer | Bytes | Assumption |
| --- | ---: | --- |
| Inputs | 139,264 | Four 32-bit index arrays and a byte mask |
| Layer checkpoints | 1,644,167,168 | 49 BF16 hidden states, recompute block intermediates |
| Routing | 42,279,428 | Saved expert IDs, weights and slopes, reusable scores and permutation, bias and load |
| Attention and residuals | 1,449,132,032 | FP32 hidden and Q/K/V work, row statistics, two 128² tiles per query head |
| Expert | 14,204,928 | Reuse a 256-token tile across all experts, keep routing adjoints |
| Vocabulary loss | 37,814,272 | Two FP32 128 × 4,096 tiles, row statistics and one weight-gradient tile |
| Staging | 28,315,648 | One expert in BF16 and FP32 plus four FP32 AdamW block buffers |

The [cut cross-entropy](https://arxiv.org/abs/2411.09009) schedule streams vocabulary tiles and recomputes logits during backward. One full FP32 logit matrix would otherwise cost 4,978,638,848 bytes. The buffer formulas are in [`moe_workspace`](../src/train/moe_pretrain.blood). The CPU test harness uses smaller ordinary tensors, including a decoded QAT view, and does not allocate this device arena.

## Compute budget

Let `M` count active matrix entries per token, including the output projection, and `C = effective_layers × query_heads × head_dim × (T + 1)` for full causal attention. Count one multiply-add as two FLOPs. Forward and backward cost approximately `6(M + C)`. One block replay, vocabulary replay and attention score recomputation raise this to `8M + 9C`. For ReLoRA, subtract two FLOPs per active frozen routed entry for the omitted weight gradient, then add eight per active factor entry. Weight sharing repeats computation with each loop.

| Tokens per update | Full train GFLOP/token | With replay | ReLoRA with replay | Updates/day at 10 TFLOP/s | At 50 TFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 22.252 | 30.073 | 26.657 | 15,826 | 79,132 |
| 4,096 | 24.668 | 33.697 | 30.280 | 6,966 | 34,831 |
| 8,192 | 29.500 | 40.944 | 37.528 | 2,810 | 14,052 |

The two rates are **illustrative sustained throughputs** for resident ReLoRA, with one full sequence per update. Divide 86,400 times the sustained FLOP/s by FLOPs/token and tokens/update. Neither rate is a device claim. The estimate omits non-matrix work, optimizer sweeps, format conversion, dispatch, imbalance, merges, I/O and evaluation. At 8,192 tokens and 10 TFLOP/s it gives about 266 tokens/s. Even one billion tokens would take about 43 days at that rate.

## Aligned NVMe streaming

[The Blood slab store](../src/train/nvme_stream.blood) supports a CPU training loop, raw layer or expert bytes, pretraining corpora and offline teacher caches. Each shard has a fixed stride from 32 KiB through 512 MiB. Slots start with a 16 KiB header and end with zero padding. A final page records the generation, kind, shard ordinal, stride, slot count, payload bytes and record count. Each read verifies SHA-256 over the metadata, payload and padding before exposing any data. A slot must also match its generation and position. This detects accidental damage. Use trusted inputs because anyone who can rewrite a file can also replace its checksum.

- **I/O.** Reads and writes require 16 KiB alignment for the address, length and file offset. Temper sets [`F_NOCACHE`](https://developer.apple.com/library/archive/documentation/System/Conceptual/ManPages_iPhoneOS/man2/fcntl.2.html) on the source and staged file and checks the [XNU `FNOCACHE` bit](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/fcntl.h) via `F_GETFL`. A failed request or missing bit stops the operation. This bypasses normal file-data caching on macOS. Filesystem metadata, device buffers and application memory still exist.
- **Two slots.** While the caller computes on L, the I/O task writes dirty L−1 and then prefetches L+1 into that same allocation. The sweep checks both buffer addresses as they alternate. First read and final write run alone. Overlap depends on compute duration and available workers.
- **Publication.** `nvme_update` locks the current file, checks its identity and stages a complete sibling generation. An ordered sync and atomic rename publish one shard. A failed read, callback or staged write discards the temporary copy. Existing readers keep their snapshot. Allow space for both generations and coordinate any multi-shard commit separately.
- **Data.** `nvme_corpus_push` splits arbitrary bytes across slots. `nvme_teacher_push` keeps each row in one slot. Its little-endian layout is a u32 token, u32 k, FP32 tail logsumexp and k pairs of u32 ID and F16 or BF16 logit. One shard uses one logit type. `nvme_cursor` checks the shard ordinal and reuses a single buffer. Read with `nvme_chunk` or `nvme_teacher_next` to EOF to validate totals.

`nvme_optimizer_update` reuses [AdamW8](../src/train/quant_opt.blood) on one 64- or 256-element block at a time, including inactive experts. The caller provides the step and gradient scale. The format also preserves Muon and NorMuon states. `nvme_moe_step` runs a forward sweep, then replays layers in reverse and updates every parameter. Its CPU scratch includes the active decoded layer, adjoints and activation checkpoints in addition to the two I/O buffers.

[Parity tests](../src/train/nvme_stream_tests.blood) trained four residual layers with a shared expert and top-2 routing across six other experts per layer for 20 updates. Mean next-token loss fell from 2.2694612357299775 to 1.375503920018673. The loss, input gradient, routing biases, weights and optimizer matched the resident control bit for bit after every update. The test compared 132,480 FP32 weights and 285,760 optimizer bytes in total.

For the projected 30B layout, one routed expert occupies 47,333,376 tensor bytes. The step and three tensor descriptors add 88 bytes, so one aligned slot needs 47,366,144 bytes. Two allocations including alignment slack take 94,765,054 bytes, 98,302 above the tensor-only ledger. One shard of 6,144 such slots plus its manifest takes 291,017,605,120 bytes. Keeping the old and new copies during publication requires 582,035,210,240 bytes before filesystem overhead.

### M1 internal SSD measurements

These are short sequential runs on a 16 GiB Apple M1 with Blood 0.0.25, 16 KiB pages and `F_NOCACHE` read back on the open descriptors. Each run used a temporary 1 GiB snapshot of 128 × 8 MiB slots plus one manifest page under `/tmp`. Every payload page had a distinct marker. Separate release-test processes read the same generated data and produced the same page signature. The control retained all 128 verified slots before touching them. The streaming process reused two, then rewrote the snapshot. All temporary files were removed.

| Transfer | Median time | Median decimal GB/s | Range, GB/s |
| --- | ---: | ---: | ---: |
| Raw read | 344.811 ms | 3.114004 | 3.114–3.124 |
| Raw write and publish | 340.969 ms | 3.149089 | 2.881–3.243 |
| Verified read | 855.680 ms | 1.252390 | 1.247–1.255 |
| Verified read, edit and publish | 1,894.585 ms | 1.131271 | 1.097–1.159 |

Raw rates use 1,073,741,824 slab bytes divided by summed transfer times. Writes include manifest and ordered commit. Hashing is outside those timers and every read is still checked. End-to-end rates include SHA-256, page touches and task scheduling, counting 1,071,644,672 payload bytes per direction. The edit changes one word per slot and publishes a complete generation. Real training adds optimizer work. SSD cache exhaustion, thermals and concurrent I/O can lower sustained rates over hundreds of GB.

| Native process | Initial peak | Peak RSS |
| --- | ---: | ---: |
| Two slots, verified scan | 7,421,952 B | 24,543,232 B |
| Same process through publication | 7,421,952 B | **24,592,384 B** |
| All slots retained | 7,208,960 B | **1,087,324,160 B** |

The highest streaming peak across three runs was 23.45 MiB versus 1,036.95 MiB in the resident control, a **97.74% reduction**. The two aligned allocations requested 16,809,982 bytes. RSS includes the runtime and excludes the compiler. This measures the storage path only.

The sequential data tests also measure RSS in separate processes. The corpus test round-tripped 100,727,722 bytes over 1,537 slots with a 192 KiB increase in peak RSS. The teacher test checked 393,216 records across three shards per precision (42,466,428 bytes total), increasing the peak by 144 KiB. Each cursor reused its original allocation. Both larger tests enforce less than 4 MiB growth.

Run the bounded measurements serially with room for two snapshots. Normal tests use small files.

```sh
for case_name in "SSD streaming" "SSD streaming" "SSD streaming" "SSD resident" \
                 "sequential corpus" "teacher cache round-trips"; do
  TEMPER_NVME_BENCH=1 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_COHORT=0 \
    BLOOD_TEST_TIMEOUT_MS=120000 blood --db .blood/build --frozen test \
    --release --engine native --show-output -k "NVMe $case_name" || exit 1
done
```

### When does compute exceed I/O?

Assume one 581,632,524,288-byte sweep per update, equal read and write volume and perfect overlap with computation. With full-parameter replay at sequence length 8,192, use **40,944,467,968 FLOPs/token**. For sustained compute rate `R` in FLOP/s and throughput `B` in bytes/s, the first compute-bound token count is `ceil(581632524288 × R / (B × 40944467968))`. Count `N = sequence length × batch size × accumulation` tokens per update. The two compute rates are scenarios, independent of the SSD. The M1 raw row uses the harmonic mean of the unrounded read and write medians.

| Storage scenario | GB/s | Seconds/sweep | Tokens at 10 TFLOP/s | Tokens at 50 TFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| M1 measured raw | 3.131448 | 185.74 | 45,364 | 226,819 |
| M1 measured with checks and publication | 1.131271 | 514.14 | 125,571 | 627,852 |
| M4 Max SSD assumption | 6 | 96.94 | 23,676 | 118,379 |
| PCIe Gen5 RTX 6000 host assumption | 12 | 48.47 | 11,838 | 59,190 |

**Accumulation changes the answer if gradients spill.** The planner charges `581632524288 + (A − 1) × 231928233984` bytes for `A` microbatches at one loop, assuming separate gradient reads and writes. With one 8,192-token sequence per microbatch, compute adds 33.54 s at 10 TFLOP/s or 6.71 s at 50 TFLOP/s. Each extra spill costs 74.06 s at the M1 raw rate, 38.65 s at 6 GB/s or 19.33 s at 12 GB/s. Only the 12 GB/s, 10 TFLOP/s case crosses over by accumulation alone, at **three microbatches (24,576 tokens)**. The others stay I/O-bound at this microbatch size.

These thresholds are projections. The fixed-traffic case assumes routed forward views are resident and all gradients are ready for a single optimizer sweep. The small CPU parity loop reads each complete slot twice and writes it once. Repeating whole-slot updates costs more than spilling just gradients. Metadata, padding, pipeline stalls and write amplification also consume bandwidth or storage endurance.

## CPU reference checks

Run the native tests from the checkout.

```sh
blood --db .blood/build --frozen test -k scale30 --engine native --show-output
blood --db .blood/build --frozen test -k NVMe --engine native --show-output
```

- [Sparse SwiGLU](../src/train/moe_pretrain.blood) uses [selection-only routing bias](https://arxiv.org/html/2412.19437v1). Top-k compares sigmoid affinity plus bias. The mixture uses normalized, uncorrected affinities. Call `moe_balance` once after summing an update's counts. Bias moves by `rate × sign(mean − count)` outside the backward graph. No capacity clipping or auxiliary loss is applied.
- [Blockwise states](../src/train/quant_opt.blood) use deterministic signed square-root companding for momentum and unsigned fourth-root companding for variance. [NorMuon](https://github.com/zichongli5/NorMuon) normalizes the polar update using a per-row EMA and restores its Frobenius norm. The test compares each optimizer at both block sizes against its FP32-state counterpart on the same held-out phases of a byte-level language task.
- [QAT and ReLoRA](../src/train/qat.blood) use symmetric Int4 or finite E4M3, seeded stochastic rounding in training and nearest-even at evaluation. Gradients use the exact sampled forward view. The STE test holds `Q(W₀) − W₀` fixed for finite differences and checks identity transfer of every parameter gradient. [ReLoRA](https://arxiv.org/abs/2307.05695) merges `(alpha/r) BA` into each base, resamples A, clears B and prunes the specified fraction of smallest-magnitude moment entries.
- [Depth recurrence](../src/train/loop_pretrain.blood) reuses the same stack for every [loop](https://arxiv.org/abs/2510.25741). An optional scalar logit interpolates the stack residual. Backward sums all visits into shared parameter gradients. Tests compare against a separately initialized six-layer decoder with copied weights.
- [The tests](../src/train/scale30b_tests.blood) enforce 1% on both the first central pair and the fitted slope, exact zeros for unselected experts, and an absolute held-out mean loss gap of at most 0.005 nats per target after 80 optimizer steps. They also compare odd-shaped physical buffers to the planner, including the last nibble and partial optimizer blocks.
