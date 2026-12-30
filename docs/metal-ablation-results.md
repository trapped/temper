# Metal training measurements

Measured on one 36 GiB M4 Max. Release builds use Blood 0.0.25. Timings describe the workloads below. The training experiments use native Blood tests so they can exercise architectures without advertising incompatible checkpoint formats.

## Cross-layer KV

[Code](../src/train/kv_sharing.blood) · [Benchmark](../scripts/bench_kv_sharing.py)

All six runs used the same seed (42), eight 512-wide layers, four 128-channel heads, SwiGLU width 1,408, untied V=8,192 SuperBPE and the same ordered [B2 windows](compute-multipliers.md). Only producers have key/value weights and key normalization. Every common parameter starts bit-identically. Each update takes two 512-token examples, with WSD warmup over 1/16 of the run and the last fifth decaying from 0.0005 to 0.00005. GEMMs use FP16 inputs with FP32 accumulation, FP32 master weights, attention and vocabulary projection.

**Budget.** Round each run to the nearest update for 483.818 trillion contraction FLOPs. The estimate counts two FLOPs per multiply-add, including both vocabulary passes, forward and reverse attention on visible pairs, extra LCKV passes and the five Muon polar iterations. It excludes padding, reductions, elementwise work and transfers. Matching this budget changes the number of examples each method sees. Wall time includes input assembly, forward, backward and optimizer synchronization. It excludes initialization, tokenization and validation.

| Method | Parameters | Steps | Train tokens | TFLOP | Val BPB ↓ | FP32 KV B/token | Train s | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unshared | 34,089,472 | 880 | 901,120 | 483.818 | 2.110793 | 32,768 | 86.767 | 10,385.6 |
| CLA g=2 | 31,991,808 | 959 | 982,016 | 484.004 | 2.095861 | 16,384 | 87.207 | 11,260.8 |
| CLA g=4 | 30,942,976 | 1,003 | 1,027,072 | 483.594 | 2.089437 | 8,192 | 96.576 | 10,634.8 |
| YOCO SWA | 32,516,224 | 948 | 970,752 | 483.974 | 2.085646 | 8,192 | 98.147 | 9,890.8 |
| LCKV m=1 | 30,418,560 | 748 | 765,952 | 483.644 | 2.198363 | 4,096 | 101.817 | 7,522.9 |
| LCKV m=2 | 30,418,560 | 701 | 717,824 | 483.639 | 2.218159 | 4,096 | 100.499 | 7,142.6 |

KV bytes are the logical retained cache divided by 512 at a 512-token context. One bank is 2 × 4 × 128 × 4 = 4,096 bytes per position. [CLA](https://arxiv.org/abs/2405.12981) uses the first layer in each group. [YOCO](https://arxiv.org/abs/2405.05254) writes 20,480 bytes per token across four 128-position local windows and one global midpoint bank. Its retained capacity averages 8,192. [LCKV](https://arxiv.org/abs/2405.10637) excludes the diagonal and starts each document with a zero attention output. Both training and scoring use m detached warmup iterations followed by two parallel passes, with gradients through both during training. Sequential decoding and physical inference memory were outside this test.

**Scoring.** Sum validation NLL and divide by 961,928 UTF-8 bytes × ln(2). Each run scored all 218,130 tokens, starting each document with BOS and carrying one token across window boundaries. Validation SHA-256 was `ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34`. The held-out shard supplied no training or tokenizer data. This single-seed screen found the lowest BPB with YOCO and the highest throughput with CLA g=2.

**Gradients.** An independent PyTorch CPU FP64 decoder checked two central differences per tensor (unit gradient direction and largest coordinate, h=1e−5), holding detached warmups fixed. Across 492 probes, maximum relative error was 2.716e−8 on CPU, 1.243e−6 on FP32 Metal and 0.001663 on mixed Metal. The largest relative whole-tensor L2 error for mixed Metal was 0.002027. Changing all inputs in an unscored packed document left the other document's loss and every parameter gradient byte-identical.

Run `make build` then `uv run --script scripts/bench_kv_sharing.py fd` for probes. Omit `fd` for the six runs with the original B2 tokenizer and window files. The harness verifies shard, tokenizer and window hashes, checks IDs against Temper and writes JSON under `.build/kv-sharing/`.

## Sparse MoE streaming

[Code](../src/apple/moe_train.blood) · [Benchmark](../scripts/bench_moe_stream.py)

Six residual SwiGLU layers, width 128, each have one 256-wide shared expert and sixteen 192-wide routed experts. The router selects two per token. This is a 7.68M-parameter synthetic next-token test with 512 positions. Routing, grouped forward, replay, all adjoints, AdamW8 on routers and Muon8 on expert matrices run on Metal. The CPU handles residuals, the terminal loss, bias balancing, slot checks and I/O. Each slot contains FP32 weights, gradients and block-256 packed optimizer state. The Metal buffer borrows the aligned slot until the command buffer completes.

| Step | Loss | Max load / mean | GPU ms | Wall ms | Submissions | Peak scratch B |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4.86840611 | 1.468750 | 94.203 | 204.218 | 12 | 14,364,160 |
| 2 | 4.86420041 | 1.359375 | 89.442 | 168.148 | 12 | 14,364,160 |

Each update accounted for 6,144 assignments with no drops. Both scans used two 12 MiB slabs (25,198,590 B including alignment allowance). With F_NOCACHE, each update read 151,027,712 B and wrote 75,513,856 B including footers. These are logical file bytes. The fixed layout rewrites 30,720,000 B of cleared gradient slots. There is no separate gradient file. Step 2 overlapped 82.933 ms of visitor and I/O work. Scratch excludes the slabs and host checkpoints.

**Recovery.** Run `python3 scripts/bench_moe_stream.py` on macOS. The harness kills its own native writer during the reverse sweep, verifies the published generation still has its original SHA-256, then retries with the saved batch and transaction ID. Step 2 matched the uninterrupted input gradient, routing, loss and all 75,513,856 file bytes, including optimizer state. SHA-256 was `f8ca51861d1853978c420c36bd643f24531d6a4e85048a4246e68959e991df0d` for this pair. Fresh runs use new random IDs. Independent small CPU controls checked top-1, top-2 and top-6 forward and adjoints, then three mixed AdamW8/Muon8 updates at 1e−5 absolute tolerance. The 30B CLI remains plan-only.

## Cached distillation

[CLI](posttrain-multipliers.md#offline-teacher-cache) · [Kernels and replay](../src/apple/distill.blood) · [Benchmark](../scripts/bench_distill_metal.py)

Run `python3 scripts/bench_distill_metal.py B3_DIR B2_DIR` after `make build`. This test used the [B3 teacher and B2 student](compute-multipliers.md) with the same 8,192-token vocabulary. It took the first two FineWeb-Edu **training** rows at length 129, yielding 256 target positions. Every replay used the same saved cache for its CPU and Metal steps, rank 8, two LoRA layers (157,696 parameters), batch 2 and LR 0.0001. Teacher cache time includes the CPU process startup, scoring and file publication. That process exited before training. Student timing includes reading targets, forward, reverse and the CPU optimizer. The file write for each metric falls outside the timer.

| Teacher support | Cache s | Cache B | Dense reference KL on that partition | CPU initial KL | Metal initial KL | Max replay Δ |
|---|---:|---:|---:|---:|---:|---:|
| 64 + tail | 1.636 | 360,448 | 0.124968285 | 0.124969224 | 0.124969230 | 3.89e−8 |
| 8,192 | 1.752 | 16,875,520 | 0.266330470 | 0.266330895 | 0.266330859 | 3.55e−8 |

The independent reference enumerated both dense distributions before F16 storage. The teacher assigned 54.10% mass on average to omitted IDs. The tail preserves that mass exactly before rounding. Grouping the tail removes 0.141362185 nats of conditional KL here. Metal's maximum per-position error against the dense marginal was 5.89e−7, and its maximum logit gradient error against the CPU adjoint was 1.34e−7. Tests also cover reverse KL, Jensen–Shannon, temperature scaling, logit soft-capping, tiny tails and full support.

For 64 + tail, the median of steps 2–10 fell from **2,894.274 ms** to **130.710 ms** (22.14×), including 42.913 ms of GPU work, 120 submissions and 3,276,800 bytes of peak Metal scratch. The full ten-step CLI took 30.581 s on CPU and 1.502 s on Metal. Final first-batch KL was 0.122543192 and 0.122543211 respectively. The full-vocabulary cache used one update as a correctness control. These are replay losses on the training batch.

**Quantized checkpoint check.** With the AOT binary, the MLX Q4 Qwen3.5-2B teacher cached the first training row at length 25 (24 targets, top 64) in 8.875 s on CPU. The matching Q4 Qwen3.5-0.8B student used 16 LoRA layers, 3,607,552 trainable parameters, rank 8 and LR 0.0001 for three steps. Forward KL fell from 0.711181 to 0.254011 on both devices. The final absolute gap was 8.98e−7. The two warmed step times averaged 7,702.154 ms on CPU and 442.355 ms on Metal (17.41×). This short run checks the quantized head with a 248,320-token vocabulary.

## Pretrained decisions

[Native API](decision-models.md#frozen-causal-backbones) · [Benchmark](../scripts/bench_decision_metal.py)

A frozen MLX Q4 Qwen3.5-0.8B checkpoint scored three questions per review in a single Metal prefill. The [public clothing review corpus](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) supplies the department, recommendation and 1–5 star rating. Each prompt included the review text and one question. The model saw no metadata or labels. The harness removed duplicate normalized reviews, split by hashed product ID and sampled in text-hash order. It fitted a scalar temperature per task on 256 reviews from 71 products, then evaluated on 512 reviews from 160 other products. Python independently checked the native NLL, multiclass Brier score and 15-bin top-confidence ECE.

| Task | Correct / 512 | Fitted T | Brier at T=1 | Brier fitted | ECE at T=1 | ECE fitted |
|---|---:|---:|---:|---:|---:|---:|
| Department, six choices | 368 | 0.853864 | 0.379460 | 0.374207 | 0.062495 | 0.044154 |
| Would recommend, binary | 272 | 3.846170 | 0.613898 | 0.491227 | 0.242430 | 0.076730 |
| Stars, five ordered levels | 228 | 0.730644 | 0.624803 | 0.625893 | 0.095825 | 0.116487 |

Temperature scaling preserved the top choice. Binary and ordered accuracy were weak. Always recommending would score 406/512, and always predicting five stars would score 268/512. The temperature fit improved held-out NLL for stars from 1.168983 to 1.167541 but worsened both Brier and ECE. These results measure this prompt and model on one product split.

**Latency.** After one warmup, 24 paired calls alternated execution order. Each used the same resident GPU path, pretokenized input, causal state (25–124 tokens, median 62) and unequal 49/23/41-token branches. Timings include embedding lookup, all decoder layers, selected output projections and synchronous answer readback. They exclude loading, tokenization and calibration fitting.

| Path | Median wall ms | Median GPU ms | Submissions | Median peak scratch B |
|---|---:|---:|---:|---:|
| Independent | 90.717646 | 84.129750 | 3 | 23,839,256 |
| Shared | 40.712480 | 38.391229 | 1 | 37,402,132 |

Sharing won all 24 pairs (2.228× by median latency) and used more scratch. Maximum probability difference was 6.66e−6 versus individual resident calls and 7.13e−6 versus ordinary full-vocabulary decoding on the warmup case. Six directed content perturbations produced zero change to sibling logits. A separate three-step CPU `temper train --recipe decision` comparison against `724e275` produced byte-identical single-question adapters.

Run `python3 scripts/bench_decision_metal.py MODEL_DIR`. The benchmark downloads a pinned CSV into a temporary directory, or accepts the original archive via `--archive`. The receipt contains aggregate metrics, timings and hashes. CSV SHA-256 was `bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0` and model SHA-256 was `f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e`.
