# Offline distillation and rollout objectives

Use [cached distillation](#offline-teacher-cache) to reuse a teacher's distributions on fixed sequences. Use [local policy updates](#local-policy-updates) to sample new answers from the live student. [Sparse-to-dense post-training](https://arxiv.org/abs/2605.12483) motivates spending verification effort on a strong teacher and transferring its behavior to a smaller model.

## Offline teacher cache

Score a fixed dataset once, then train students with matching tokenizer files. This local CPU example uses the built-in decoder and a [quantized](usage.md#quantize-a-checkpoint) copy to exercise the workflow without a download.

```sh
temper quantize test/tiny-qwen3 -o ./teacher --verify
temper distill cache examples/support.jsonl --teacher ./teacher --plan
temper distill cache examples/support.jsonl --teacher ./teacher -o ./cache \
  --top-k 64 --temperature 1.0
temper distill train ./cache --model test/tiny-qwen3 --plan
temper distill train ./cache --model test/tiny-qwen3 --loss forward-kl \
  --iters 12 --batch-size 3 --lora --rank 8 --adapter-path ./student
temper infer test/tiny-qwen3 --adapter ./student "Hello" --device cpu --max-tokens 1 --json
```

**Inputs.** Each unweighted JSONL row can contain `text`, a `prompt` and `completion` pair, or chat `messages`. Text trains next-token predictions including EOS. Chat uses the assistant mask. A prompt alone, or a chat ending in a user or tool turn, yields one distribution at the start of the reply. Its final alignment marker never enters the decoder or loss. Cache plans tokenize and count targets without scoring or creating files. The limit defaults to the smaller of the teacher context and 8,192 tokens. Set `--max-length` explicitly to allow truncation of supervised rows. Prompt-only rows must fit.

**Integrity.** Keep the entire cache directory private. The IDs in `sequences.nvme` can reveal the original text. `targets.nvme` holds F16 top-k scores and an FP32 log-sum-exp over all omitted logits. The directory is published atomically with `manifest.json` and `manifest.sha256`. The manifest binds both file digests, the exact tokenizer file SHA-256, vocabulary size, k and temperature. Rebuild the cache if any of these inputs change. `dataset_sha256` covers trimmed nonempty lines with one LF each. Checksums detect corruption. Only use caches from trusted sources.

**Training.** `--plan` verifies both files in full and checks the student vocabulary and tokenizer before any update. Training uses the same checks, then streams one aligned `F_NOCACHE` slab per file on macOS. No teacher weights or source rows are needed. `staging_bytes` counts the two cursor buffers including alignment slack. Decoder memory, gradients and optimizer state are separate.

Choose `forward-kl`, `reverse-kl` or `js`. Each update averages the gradients over the actual target tokens in its batch. The last batch can be shorter. The default is one pass with batch size 1. `--iters` counts optimizer updates and repeats the cache in order as needed. `--learning-rate` defaults to 0.0001 for LoRA and 0.00001 for dense updates. Use `--json` for structured reports.

**Device.** The offline student defaults to CPU. Use `temper distill train ./cache --model STUDENT --device metal` on Apple silicon or `--device auto` for platform selection. Cache creation still runs on CPU. On supported vocabulary heads, Metal computes both the selected scores and the omitted log-partition in bounded batches. Replay sends a gradient to every omitted logit. The tail preserves total probability but loses the teacher's relative preferences within it. See [CPU and Metal measurements](metal-ablation-results.md#cached-distillation).

**Outputs.** Supply a new directory with `--adapter-path` or use the generated path under `TEMPER_HOME/distill`. LoRA writes standard MLX and PEFT weights plus a manifest. `--dense` trains full matrices for the selected decoder projections and merges them into a standalone checkpoint. The plan reports the layer and parameter counts for both modes. `metrics.jsonl` records each update. `distill.json` compares the first training batch before and after the run. Use a held-out evaluation to assess generalization.

### Online distillation

For student-generated completions, use a live teacher with matching token IDs, BPE merges and special tokens. The shortcut forwards [training options](training.md) to `temper train --recipe distill`. Supply prompts or chats ending before the reply.

```sh
printf '%s\n' '{"prompt":"What is two plus two?"}' > prompts.jsonl
temper distill prompts.jsonl --model test/tiny-qwen3 --teacher ./teacher \
  --device cpu --max-new-tokens 8 --plan
```

### Blood API

[The lower-level API](../src/train/distill_cache.blood) also supports mixed losses, optional hidden targets and one update over a complete shard.

1. Prepare an ordered shard of ordinary `Sequence` values with matching token IDs and label masks. Teacher and student must agree on tokenizer semantics. Each row describes the distribution predicting the **next** unmasked token. Masked prompts still condition the hidden state.
2. Call `kd_export` with a frozen teacher. Save the returned `KdShard` descriptor with the corresponding sequences, then release the teacher, its backend and mapped weights. Use one unique path per shard. With `hidden: true`, preserve the paired `.hidden` file too.
3. For each epoch, load one shard descriptor and its sequences at a time. `kd_step` checks the generation, ordinal, vocabulary, complete token and mask fingerprint, record count and labels. It updates the decoder adapters once per shard using a token mean. A zero learning rate evaluates without updating. A late checksum failure discards partial gradients before AdamW.

```blood
// Export phase
let fmt = KdFormat { ordinal: 0,kind: NVME_F16,k: 64,temperature: 1.25 }
let descriptor = std.json.encode(kd_export(path,teacher,teacher_shape,seqs,fmt)?)

// Student phase, after closing the teacher
let shard = std.json.decode<KdShard>(descriptor)?
let kd = KdStudent { mix: KdMix { forward: 0.6,reverse: 0.2,js: 0.2 } }
let result = kd_step(path,shard,seqs,mut student,shape,mut opt,mut kd,0.002)?
```

The [NVMe store](single-node-30b.md#aligned-nvme-streaming) uses one cursor slab per file. A top-64 record costs **396 bytes** before slab overhead, including 32-bit IDs, F16 or BF16 scores and the FP32 tail log-partition. The student keeps one vocabulary row at a time, its ordinary decoder activations and the current shard's inputs. The teacher weights are absent. Optional hidden targets add `4 × teacher_width` bytes per label. To learn a row-major student-to-teacher map, set `kd.projection = kd_projection(move weights, cosine_weight, mse_weight)?` with shape `[teacher_width, student_width]`. Keep the projection and its AdamW state across shards.

### What the tail preserves

Export centers the teacher logits and divides by temperature before selecting and encoding the scores. It computes the omitted logsumexp directly, avoiding cancellation when the selected probabilities nearly sum to one. The student uses the same temperature and the **teacher's** support. Re-export to change temperature. The aggregate tail cannot be re-tempered exactly.

Let `P` and `Q` denote teacher and student probabilities over the k selected IDs plus one bin for all other IDs, and `M = (P + Q) / 2`. `KdMix` normalizes nonnegative weights on forward KL, reverse KL and symmetric Jensen–Shannon divergence. The default is pure forward KL. For a bin j the three derivatives with respect to its temperature-scaled logit are

- `Qj − Pj` for forward KL
- `Qj × (log(Qj/Pj) − KL(Q‖P))` for reverse KL
- `0.5 × Qj × (log(Qj/Mj) − KL(Q‖M))` for JS

The tail derivative reaches every omitted student logit in proportion to its conditional probability inside the bin. Backpropagation also includes temperature, model logit scaling and soft-capping. Full-vocabulary KL equals the binned KL when support is complete or both conditional tails agree. In general the cache loses within-tail information. For example, forward KL omits `Ptail × KL(Pconditional‖Qconditional)`.

## Local policy updates

An ordinary verifier keeps the existing GRPO path. Opt in through the existing verifier argument vector. Use `@temper/frontier-v1` first, the mode second and the deterministic verifier command after it. The operator's command receives the usual [verifier request](training.md). The marker and mode stay in the local run plan. Use this path without remote submission, peers or multi-turn environments.

```sh
temper train examples/rlvr.jsonl --recipe rlvr --model qwen3.5 --device cpu \
  --verifier '["@temper/frontier-v1","sapo+dynamic","temper","verify"]'

temper train prompts.jsonl --recipe rlvr --model qwen3.5 --device cpu \
  --group-size 16 --verifier '["@temper/frontier-v1","ipo+dynamic+ttrl"]'
```

Use an external checker that can distinguish the sampled answers. A model that never solves a prompt can exhaust the dynamic budget. For TTRL, use an unlabeled JSONL dataset such as `{"prompt":"Which choice is correct? Return A or B."}`, and omit the external command.

### Objectives and sampling

[The policy module](../src/train/rlvr_frontier.blood) uses group-centered advantages and retains the existing KL reference, including a warm-start adapter. Let `r` be the current probability divided by the sampling probability, `A` the response advantage and `ε` the existing `--clip-epsilon`. Except for DAPO, the implementation scores the response before decoder replay. This extra pass makes sequence-level control possible and costs compute.

| Mode | Policy term to maximize | Reduction |
| --- | --- | --- |
| [`dapo`](https://arxiv.org/abs/2503.14476) | Existing clipped ratio. Positive advantages cap at `1 + 1.4ε`, negative advantages floor at `1 − ε`. | Token mean |
| [`sapo`](https://arxiv.org/abs/2511.20347) | `A × (4/τ) × sigmoid(τ(r − 1))` with `τpos = 1.0` and `τneg = 1.05`. | Token mean within each response, then response mean |
| [`gspo`](https://arxiv.org/abs/2507.18071) | One `exp(mean(log r))` per response, clipped on the advantageous side at `1 ± ε`. | Response mean |
| [`cispo`](https://arxiv.org/abs/2506.13585) | `A × stop_gradient(clip(r, 1 − ε, 1 + ε)) × log π`. The clipped weight still drives the policy gradient. | Token mean |
| [`ipo`](https://docs.primeintellect.ai/prime-rl/ipo) | Keep `A × r` when the absolute probability change is at most 0.3, independently of advantage sign. | Token mean including masked positions |
| `ipo-ratio` or `ipo-both` | Apply the [IcePop ratio band](https://www.primeintellect.ai/rl-glossary/importance-sampling) `[0.2, 5]` alone or together with the probability mask. | Same as IPO |

IPO trust masks suppress both policy and KL contributions. For very rare tokens Temper caps the retained importance ratio at 10,000 with a straight-through log-ratio derivative, following the [prime-rl loss implementation](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/src/prime_rl/trainer/rl/loss.py).

- **`+dynamic`** collects the full requested number of informative groups before backward. It filters tied raw rewards before length shaping can turn uniform failure into apparent signal. It also checks final reward variance. Replacements use seeded draws from the training split, visiting unused prompts first. The default allows eight extra groups per batch. Exhaustion stops the round before committing RNG or optimizer changes. Generation counts and hashes include rejected draws. Rewards and gradients use the retained groups.
- **[`+ttrl`](https://arxiv.org/abs/2504.16084)** takes a repeated plurality of completed visible answers or final boxed values. Lexicographic order resolves frequency ties. Blank, malformed or truncated answers cannot win. At least two distinct valid answers are required, one repeated. A degenerate group receives zero rewards. A usable vote assigns one to matching answers and zero otherwise. Agreement can reinforce an incorrect answer.
- **Asynchronous inputs.** Native producers pass the oldest sampled policy version for the whole prompt group to `frontier_offer`. Delayed groups require their actual behavior log probabilities. The [INTELLECT-3](https://arxiv.org/abs/2512.16144) lag bound defaults to `Frontier.max_off_policy_steps = 8`. A lag of eight published rounds is admitted, nine is dropped before centering, and future versions fail. An outer round publishes one version regardless of its inner policy steps. The local CLI samples synchronously. The admission API adds no network transport.

## Reproduce the CPU checks

Run the [native tests](../src/train/posttrain_tests.blood) from the checkout. The second command expands only the bounded storage exercise and isolates its process for peak RSS.

```sh
BLOOD_NO_VERDICT_CACHE=1 blood --db .blood/build --frozen test \
  --release --engine native --show-output -k posttrain

TEMPER_NVME_BENCH=1 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_COHORT=0 \
  BLOOD_TEST_TIMEOUT_MS=120000 blood --db .blood/build --frozen test \
  --release --engine native --show-output -k "posttrain bounded"
```

### M1 measurements

| Check | Result |
| --- | --- |
| Real two-layer decoder, 57 labels, 18 AdamW steps | F16 mixed loss 0.119296 → 0.003851. BF16 plus learned hidden projection 0.256408 → 0.008752. The teacher was closed before student allocation. |
| Independent dense softmax reduced to the same bins, 60 rows per format | Maximum absolute error across KL and JS was 0.00008203 for F16 and 0.00047908 for BF16. FP32 was within 4.77 × 10⁻⁸. |
| Separate bigram student, four passes over two top-64 shards | 25,952,256 payload bytes, 262,144 rows read, 1,592 slab reads, 64 AdamW updates. Mean loss 0.543817 → 0.215490 → 0.053992 → 0.010103. Peak RSS grew by 64 KiB in the isolated run. |
| Policy stability | 7,704 cases across log-ratios −20 through +20, both signs and KL on/off. All 15,408 token coefficients and all losses finite. |
| Backfill and lag | A tied group followed by a useful replacement yielded two identical updates on replay. Nine tied groups exhausted the budget with unchanged weights and RNG. Adding an expired group left the resulting optimizer state byte-identical. |
| Label-free CLI exercise | A small SFT warm start followed by `ipo+dynamic+ttrl` produced 48 generations and six optimizer updates over three rounds. Answer quality was unmeasured. |

The tests check both the inner central difference and the slope fitted over ±h and ±2h against **0.01 relative error**. For detached importance weights the anchor stays fixed across both perturbations. The decoder tests probe the largest-magnitude gradient of each A and B factor class in each layer. These measurements cover the M1 CPU path only.

| Gradient | Coordinates | Worst first pair | Worst fit |
| --- | ---: | ---: | ---: |
| Forward KL | 3 | 1.620e−8 | 4.281e−8 |
| Reverse KL | 3 | 5.263e−8 | 7.753e−8 |
| JS and mixed | 6 | 4.180e−8 | 6.485e−8 |
| Omitted logits | 16 | 5.383e−8 | 9.939e−8 |
| Isolated tail term | 7 | 2.069e−8 | 7.034e−8 |
| Cosine, MSE and combined projection | 48 | 2.510e−7 | 2.552e−7 |
| SAPO | 44 | 1.208e−6 | 4.218e−6 |
| GSPO | 44 | 6.336e−8 | 1.397e−7 |
| CISPO | 44 | 4.347e−8 | 4.347e−8 |
| IPO with probability, ratio and joint masks | 135 | 5.062e−8 | 7.553e−8 |
| Decoder LoRA across SAPO, GSPO, CISPO and IPO | 16 | 1.128e−4 | 5.732e−5 |
