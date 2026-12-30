# Speculative drafts

Cache the frozen target once, train from the cache alone, then verify the draft against the same target. Use new output directories for each run.

```sh
printf '%s\n' '{"text":"ABCABCABCABC"}' '{"prompt":"say ABC","completion":"ABC"}' '{"prompt":"ABC"}' > train.jsonl
printf '%s\n' '{"text":"ABCA"}' > prompts.jsonl
temper draft cache train.jsonl --target test/tiny-qwen3 -o cache --tap-layers 0,last
temper draft train cache -o eagle --arch eagle --hidden 32 --iters 20 --batch-size 3
temper draft eval eagle --target test/tiny-qwen3 --dataset prompts.jsonl --lookahead 4 --max-tokens 12 --json
```

Replace `test/tiny-qwen3` with a local model directory for real training. Use `text` for raw prefixes or `prompt` and `messages` for chat. An explicit `--max-length` allows truncation. Add `--plan` to cache to estimate disk use without scoring, or to train to verify the cache without writing a checkpoint.

## Cache and training

The target streams each example through the decoder once. Post-layer taps use ascending zero-based indices, defaulting to the first, middle and last layers. The page-aligned `data.nvme` file uses `F_NOCACHE` on macOS and includes token IDs, boundaries, masks, FP32 taps, top-k logits and the FP64 logsumexp of the omitted logits at the cache temperature. Forward KL, reverse KL and JS compare the same partition on both sides. The tail has its exact aggregate mass. Its individual teacher probabilities are unavailable unless the cache covers the whole vocabulary.

Cache and checkpoint directories publish atomically. SHA-256 manifests cover the data or weights, tokenizer files and model identity. Evaluation also checks the target architecture and weights. Keep the original cache and checkpoints private, as they contain information from the input data.

```sh
temper draft train cache -o control --arch eagle --hidden 32 --iters 0
temper draft train cache -o parallel --arch dflash --block-size 8 --loss js
temper draft train cache -o decoder --arch standalone --layers 2 --device metal
```

- **Eagle** uses [EAGLE-3](https://arxiv.org/abs/2503.01840)-style feature conditioning. It projects the concatenated taps and combines them with the shifted token embedding. Training feeds predicted features forward for `--unroll-steps` steps (default 3) with gradients through the unroll.
- **DFlash** uses a [DFlash](https://arxiv.org/abs/2602.06036)-style bidirectional denoiser. The taps and known anchor token condition an entire masked block. The draft predicts all positions in one pass without seeing future tokens.
- **Standalone** is a causal Qwen3.5 text decoder with tied embeddings and the original target vocabulary. It runs without hidden-state taps.

Training defaults to one pass with a possibly shorter final batch. Use `--iters 0` for a seeded untrained control. The loss report compares the same first batch before and after training. `--device auto` selects Metal on macOS. Metal accelerates matrix products while the host handles loss reductions and AdamW.

## Loader compatibility

All three exports work with `temper draft eval`. The conditioned formats are native to Temper. The standalone export also works as an ordinary checkpoint with `temper infer`, `temper quantize`, Inferrax `decode` and MLX-LM.

**Inferrax 0.1.1 cannot use a generic standalone checkpoint with `batch --draft`.** Its speculative loader expects a DFlash2 companion or a supported MTP format. With the standalone Qwen3.5 export it exited with `DFlash2 config.json missing dflash_config`. Temper's conditioned DFlash export has its own layout. Use `temper draft eval` for speculative verification.

The two-layer export produced identical six-token greedy continuations in Temper, Inferrax `decode` and MLX-LM 0.32.2. Temper also verified its quantized export. Prefer two or four layers with MLX-LM 0.32.2. For the one-layer recurrent-only checkpoint, call `model.model.pipeline(mx.distributed.init())` after `model, tokenizer = mlx_lm.load(path)` with `import mlx.core as mx` to initialize its layer indices before the first forward pass.

## Measuring acceptance

Choose `--lookahead` 1, 2, 4 (default) or 8. DFlash proposes at most its configured block size. A one-token budget or an immediate stop uses only the target's first token, with zero verification steps and no acceptance observations.

The target chooses the first token. Each verification checks a candidate block in a single causal target pass, accepts the matching prefix and emits the target correction or bonus when budget permits. After rejection, replaying the committed prefix restores recurrent and convolution state as well as KV state. An independent greedy target-only run then checks every output ID, including any stop token. A mismatch fails evaluation.

- `tau` counts accepted draft tokens per verification, excluding the initial token, corrections and bonuses.
- `alpha[j]` divides accepted tokens at a position by attempts that reached it. Check `attempts[j]` before interpreting a zero. The CLI shows `n/a` when there were no attempts.
- `size_ratio` divides draft weight-file bytes by target weight-file bytes. `--json` includes counts, both token digests and separate elapsed times for speculative and target-only generation.

### M4 Max example

The frozen target was Qwen3.5-0.8B MLX 4-bit. From the [FineWeb-Edu training shard](compute-multipliers.md), take the first 108 trimmed documents with at least 512 characters and distinct IDs, URLs and 96-character prefixes. Cache the first 512 characters of the first 96 documents as raw text. Evaluate on the first 96 characters of each remaining document. The validation shard was unused.

Caching with `--max-length 64 --top-k 64 --temperature 1 --tap-layers 0,12,23` produced 6,048 labels and 83,640,320 bytes of NVMe records. Two-layer Eagle used width 64, unroll 3, batch size 1, forward KL and learning rate 0.003. Metal training took 59.868 s for 192 updates and 12,096 labels. First-batch loss fell from 9.755911 to 4.247204. Draft weights occupied 64,554,800 bytes against 625,229,487 target bytes (10.325%).

| Updates | Accepted / verifies | τ | Accepted / attempts by position | Greedy match | Speculative | Target only |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 3 / 370 | 0.008108 | 2/370, 1/1, 0/1, 0/0 | 384/384 | 22.361 s | 7.163 s |
| 192 | 80 / 294 | 0.272109 | 62/294, 15/61, 2/14, 1/2 | 384/384 | 18.287 s | 7.243 s |

Both runs used `--lookahead 4 --max-tokens 32`. Acceptance improved, though speculative verification remained slower than target-only decoding on these 12 prompts. The last position had only two attempts after training.

Run `uv run --script scripts/verify_draft.py` for independent float64 central differences across all three architectures and losses. It writes per-tensor errors to `.build/draft/gradients.json`.
