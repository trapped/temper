# Speculative drafts

Cache the frozen target once, then train and verify a draft against that checkpoint. Pass the same target to training to share its vocabulary weights. Use new output directories for each run.

```sh
printf '%s\n' '{"text":"ABCABCABCABC"}' '{"prompt":"say ABC","completion":"ABC"}' '{"prompt":"ABC"}' > train.jsonl
printf '%s\n' '{"text":"ABCA"}' > prompts.jsonl
temper draft cache train.jsonl --target test/tiny-qwen3 -o cache --tap-layers 0,last
temper draft train cache -o eagle --target test/tiny-qwen3 --arch eagle --hidden 32 --iters 20 --batch-size 3 --warmup-steps 2 --schedule cosine
temper draft eval eagle --target test/tiny-qwen3 --dataset prompts.jsonl --lookahead 4 --max-tokens 12 --json
temper infer test/tiny-qwen3 ABCA --raw --draft eagle --lookahead 4 --max-tokens 12 --json
```

Replace `test/tiny-qwen3` with a local model directory for real training. Use `text` for raw prefixes or `prompt` and `messages` for chat. An explicit `--max-length` allows truncation. Add `--plan` to cache to estimate disk use without scoring, or to train to verify the cache without writing a checkpoint.

## Cache and training

The target streams each example through the decoder once. Post-layer taps use ascending zero-based indices, defaulting to the first, middle and last layers. The page-aligned `data.nvme` file uses `F_NOCACHE` on macOS and includes token IDs, boundaries, masks, FP32 taps, top-k logits and the FP64 logsumexp of the omitted logits at the cache temperature. Forward KL, reverse KL and JS compare the same partition on both sides. The tail has its exact aggregate mass. Its individual teacher probabilities are unavailable unless the cache covers the whole vocabulary.

Cache and checkpoint directories publish atomically. SHA-256 manifests cover the data or weights, tokenizer files and model identity. Evaluation also checks the target architecture and weights. Keep the original cache and checkpoints private, as they contain information from the input data.

```sh
temper draft train cache -o control --arch eagle --hidden 32 --iters 0
temper draft train cache -o parallel --target test/tiny-qwen3 --arch dflash --block-size 8 --loss js
temper draft train cache -o decoder --arch standalone --layers 2 --device metal
```

- **Eagle** uses [EAGLE-3](https://arxiv.org/abs/2503.01840)-style feature conditioning. It projects the concatenated taps and combines them with the shifted token embedding. Training feeds predicted features forward for `--unroll-steps` steps (default 3) with gradients through the unroll.
- **DFlash** uses a [DFlash](https://arxiv.org/abs/2602.06036)-style bidirectional denoiser. The taps and known anchor token condition an entire masked block. The draft predicts all positions in one pass without seeing future tokens.
- **Standalone** is a causal Qwen3.5 text decoder with tied embeddings and the original target vocabulary. It runs without hidden-state taps.

For Eagle and DFlash, `draft train --target MODEL` checks the target weights, architecture and tokenizer against the cache. It uses the frozen token lookup and the target's actual output head, including untied heads, logit scaling and soft caps. At unequal widths, the draft learns `embed_proj` and `head_proj`. Equal widths use the target directly. Neither frozen table enters the optimizer or draft file. Omit `--target` for cache-only training with a tied trainable table. Existing self-contained drafts still load.

The default learning rate is constant. Set `--warmup-steps N` for linear warmup to `--learning-rate`, then use `--schedule cosine` for cosine decay or `--schedule wsd` to hold the peak until the final fifth of updates before cosine decay. The floor is `--min-lr` (default zero). Warmup counts optimizer updates within `--iters`.

Eagle and DFlash rotate their training anchors to match the shifts that follow corrections and bonus tokens during decoding. For a window of width `block_size × unroll_steps`, the phase is the zero-based sequence index plus the epoch, modulo the width. Each supervised span starts with a window shortened by that phase. Subsequent windows use the full width until the next mask or document boundary. Every supervised label contributes exactly once per epoch.

Training defaults to one pass with a possibly shorter final batch. Use `--iters 0` for a seeded untrained control. The loss report compares the same first batch before and after training. `--device auto` selects Metal on macOS. Metal accelerates matrix products while the host handles loss reductions and AdamW.

## Greedy inference

Use `temper infer MODEL PROMPT --draft DIR` with a base or merged checkpoint and temperature zero. The normal prompt template, token IDs, stop strings, streaming, first-token logits and JSON output still apply. The model and tokenizer hashes must match the draft manifest. On Metal, the decoder caches immutable draft projections for the session, batches sibling projections and scores only the requested DFlash rows.

## Loader compatibility

Inference caches the ordered weight digest under `$TEMPER_HOME/draft-receipts`. A changed shard path, device, inode, length, nanosecond modification time or change time forces a fresh hash. Keep the local receipt directory trusted. Use `--verify-target` to recompute the full digest, for example on a shared filesystem. Cache creation, training and evaluation always hash any supplied target directly.

For unscaled, uncapped dense Metal heads, two reductions return a 16-byte result per row. Ties choose the lowest token ID. Nonfinite or subnormal logits take the host path. Compare speculative timings with plain decoding on the same prompts because acceptance and hardware determine the overall gain.

All three exports work with `temper draft eval` and `temper infer MODEL --draft DIR`. The conditioned formats are native to Temper. The standalone export also works as an ordinary checkpoint with `temper infer`, `temper quantize`, Inferrax `decode` and MLX-LM.

**Inferrax 0.1.1 cannot use a generic standalone checkpoint with `batch --draft`.** Its speculative loader expects a DFlash2 companion or a supported MTP format. With the standalone Qwen3.5 export it exited with `DFlash2 config.json missing dflash_config`. Temper's conditioned DFlash export has its own layout. Use `temper draft eval` for speculative verification.

The two-layer export produced identical six-token greedy continuations in Temper, Inferrax `decode` and MLX-LM 0.32.2. Temper also verified its quantized export. Prefer two or four layers with MLX-LM 0.32.2. For the one-layer recurrent-only checkpoint, call `model.model.pipeline(mx.distributed.init())` after `model, tokenizer = mlx_lm.load(path)` with `import mlx.core as mx` to initialize its layer indices before the first forward pass.

## Measuring acceptance

Choose `--lookahead` 1, 2, 4 (default) or 8. DFlash proposes at most its configured block size. A one-token budget or an immediate stop uses only the target's first token, with zero verification steps and no acceptance observations.

The target chooses the first token. Each verification checks a candidate block in a single causal target pass, accepts the matching prefix and emits the target correction or bonus when budget permits. Verification appends to the live cache and defers sliding-window eviction. If `j` guesses match, it keeps the pending token and those `j` rows, restores the corresponding recurrent, convolution and lexical state, and reads the accepted tap row directly. Each LoopRes visit has its own slot. Standalone proposals use the same rollback mechanism. When all proposals match, only the last unseen proposal needs to advance the standalone decoder.

Rollback cost is independent of prefix length. Snapshot memory scales with the lookahead and non-KV state size, which can be significant for DeltaNet. Prefill captures only the final tap row. `target_forwards` excludes prefill and must equal `verify_steps`. A replay fails evaluation. An independent greedy target-only run checks every output ID, including any stop token. A mismatch fails evaluation.

- `tau` counts accepted draft tokens per verification, excluding the initial token, corrections and bonuses.
- `alpha[j]` divides accepted tokens at a position by attempts that reached it. Check `attempts[j]` before interpreting a zero. The CLI shows `n/a` when there were no attempts.
- `size_ratio` divides draft weight-file bytes by target weight-file bytes. `--json` includes counts, both token digests and separate elapsed times for speculative and target-only generation.

### Repeated measurements

```sh
python3 scripts/bench_draft.py parallel --target test/tiny-qwen3 --dataset prompts.jsonl --lookahead 4 --max-tokens 12 --rounds 4
```

The runner alternates `--order draft-first` and `--order target-first`. Each pair uses one loaded target and the same prompts, device and budget. Times include prompt prefill and generation, excluding model loading, checksum validation and tokenization. The runner requires exact ID and SHA-256 parity, zero replays and unchanged inputs across all rounds. Speedup is the target-only median divided by the speculative median.

Run `uv run --script scripts/verify_draft.py` for independent FP64 central differences across all three architectures and losses, including projected and direct frozen heads and rotated Eagle and DFlash windows. It writes per-tensor errors to `.build/draft/gradients.json`.

### M1 measurement

This measurement used the fixed-anchor training recipe at `2263325`, before anchor rotation. On a 16 GB Apple M1, a shared DFlash draft for Qwen3.5-0.8B 4-bit **did not speed up greedy generation**. It accepted 18 guesses across 72 verifications per round (τ = 0.250). The first position matched 17/72 times (α₁ = 0.236) and the second 1/17 (α₂ = 0.059). Each round made exactly 72 target calls after prefill and replayed zero prefixes.

The split uses Markdown files in `docs` at commit `6ba903f`. Split each file on blank lines, collapse whitespace, keep paragraphs starting with an ASCII capital and at least 96 characters, and deduplicate by the first 96 characters across both sets. Use raw `text` rows.

- Train on the first 400 characters of up to eight qualifying paragraphs per file, in order from `training`, `distributed`, `control-models`, `decision-models`, `editing`, `compute-multipliers`, `single-node-30b` and `tokenization`. This yields 61 rows.
- Hold out the first 96 characters of two qualifying paragraphs each from `remote`, `validation` and `roadmap`. The six prompts share no training prefix of that length.

The cache used 48 tokens per row at most, top 64, temperature 1 and taps 0, 12 and 23. Two passes over 2,784 labels trained one layer of width 96 with block size 2, forward KL, batch size 1, 122 updates, WSD, eight warmup steps, peak rate 0.003 and floor 0.0003. The first-batch loss fell from 7.148 to 2.400. Draft weights occupied 2,337,952 bytes (584,160 trainable parameters) against 625,229,487 target bytes.

Each timing covers all six prompts with lookahead 2 and a budget of 16 tokens each on Metal. Four rounds alternated which path ran first. All 96 IDs matched in every round. The ratio uses unrounded medians.

| Wall time in seconds | Target median (range) | Speculative median (range) | Target / speculative |
| --- | ---: | ---: | ---: |
| Loaded model, including prefill | 5.650 (5.490–6.050) | 8.217 (7.942–8.414) | 0.688× |
| Full CLI, one process per prompt | 6.839 (6.777–6.902) | 11.846 (11.629–11.971) | 0.577× |

The CLI comparison used `temper infer` with `--raw --json --device metal --max-tokens 16`, adding `--draft DIR --lookahead 2` for the speculative runs. The complete JSON outputs matched. These measurements cover the M1 only.

| SHA-256 | Digest |
| --- | --- |
| Frozen target weights | `f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e` |
| Held-out JSONL | `cfafe57b5390d1ed63e0b4914a0d1d27fdd3b906b169dad4c63afcfbab7ce5e2` |
| Greedy token IDs, both paths | `ae04eae34915c7a6fb00121247eb790c069c8af2d31375b764ee2c0610e16d3a` |
