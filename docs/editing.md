# Weight-space editing

`temper edit` reads a local safetensors checkpoint and publishes a standalone model. Start with `--plan` to check the data, selected layers, writer names and output tensor bytes. Use `--verify` to reload the staged model, check the tokenizer and frozen tensors, and probe for finite logits.

```sh
temper edit abliterate ./model --positive pos.jsonl --negative neg.jsonl \
  --layers 2,4-6 --rank 2 --preserve-norm -o ./projected --plan

temper edit thinkingless ./model --thinking reasoning.jsonl --direct short.jsonl \
  --control-out ./control -o ./direct --verify --json

temper edit lobotomize ./model --forget target.jsonl --retain canaries.jsonl \
  --retain-rank 2 --alpha 0.25 --min-drop 0.01 --max-retain-delta 0.05 \
  -o ./candidate --json
```

### Choose layers and strength from canaries

```sh
temper edit thinkingless ./model --thinking reasoning.jsonl --direct short.jsonl \
  --retain canaries.jsonl --auto --max-retain-delta 0.02 -o ./candidate --json
```

For `thinkingless`, `--retain` protects the leading right singular vector of the pooled canary activations. Use `--retain-rank K` for more axes or zero to measure drift only. For `abliterate`, protection requires an explicit positive rank. The contrast and its control are orthogonalized against these axes before writing.

All three projection commands support `--auto` with labeled retain rows. Temper ranks the candidate layers by squared mean separation relative to within-set variance and keeps the top floor of the square root of the candidate count. It starts at `--alpha` (default 1), halves it after a failed gate, and tests at most ten strengths. Each attempt starts from the original weights and reloads the rounded output. Both the token-weighted mean and every retain row must stay within the absolute NLL limit, default 0.02 nats for automatic selection. The forget and control gates still apply to `lobotomize`. Failure leaves the destination untouched. Include representative math and code canaries and check independent tasks too.

## Add recurrent depth with LoopRes

[ReDAPT](https://arxiv.org/pdf/2612.44397v1) reuses the middle layers of a trained decoder. Convert a standalone LFM3, plain transformer, Qwen3.5 or Muse safetensors checkpoint. Fuse existing adapters first.

```sh
temper edit loop ./lfm3 --passes 3 --plan --json
temper edit loop ./lfm3 -o ./loop --passes 3
temper edit loop ./lfm3 -o ./gated --passes 3 --gated
temper infer ./loop "What is 23 times 17?" --max-tokens 32
```

The first and last `floor(L/4)` layers run once. Each pass runs two consecutive blocks from the remaining layers, with the extra layer in the second block for odd core depths. LFM3 runs layers 0–5, then 6–11 and 12–17 three times, then 18–23. That gives 48 layer visits with 24 physical layers. Token positions repeat across passes. Each visit has private KV, convolution or recurrent state.

With `--gated`, the first pass runs the unmodified core. Each later pass computes a candidate `F(x)` and writes `x + a sigmoid(wᵀ RMSNorm(x) + b) (F(x) − x)` per token. Each pass has its own vector, bias and gain. All start at zero, so conversion preserves the original logits exactly and the gain can learn immediately. CPU and Metal share this pass boundary. The config records `temper_loop_gated`.

Without `--gated`, each attention or convolution branch and each feed-forward branch reads a weighted mixture of the prelude, both previous blocks when available, the completed block in this pass and the partial sum in the current block. The coda reads the prelude and both blocks from each of the last two passes. The score combines a learned source key and query with a content score on the RMS-normalized source (Appendix B.1). Zero queries and content vectors, unit scales and seeded Gaussian keys initialize uniform reads. A one-pass conversion still uses these reads. Keep the original checkpoint as the ordinary decoder baseline.

`--passes` defaults to 3 and accepts 1–16. The output must be new. Temper preserves the source tensor files, adds `loopres.safetensors` and an index, and records `temper_loop_passes` in the config. LFM3 with three passes adds 499,712 FP32 coefficients. The exporter reloads the staged model and checks finite logits before publication. Use a runtime that understands these residual reads. Continue with [SFT and offline distillation](training.md#train-a-loopres-decoder).

## Pruning routed experts

[PURGE](https://arxiv.org/abs/2612.50731) removes whole routed experts from standalone Inkling, Neutrino and Qwen4 safetensors checkpoints. Run a plan first to check the tensor layouts, calibration rows and expected payload size. A plan writes nothing and does not fit the mask.

```sh
temper edit prune ./model --keep 64 --layers 0,1 \
  --calibration tests/fixtures/purge-fit.jsonl --plan --json

temper edit prune ./model --keep 64 --layers 0,1 \
  --calibration tests/fixtures/purge-fit.jsonl \
  --retain tests/fixtures/purge-held.jsonl -o .build/pruned --verify --json
```

Choose `--keep M` or `--ratio R`. The latter removes `floor(R × E)` experts from each selected layer of width E. Layers are zero-based, with inclusive ranges and a default of `all`. Each source needs at least K + 2 experts, where K is the native number selected per token. Keep at least K and fewer than E. Shared experts stay unchanged.

Use JSONL text, prompt/completion or chat messages. For reasoning traces, give the assistant both `reasoning_content` and `content`. A prompt alone contributes its last prediction position. Each row runs through the unpruned decoder. Temper captures the input to each selected router, including each visit to a repeated layer. The existing Metal expert projections run on macOS and the CPU path runs on Linux.

- The position predicting the closing delimiter gets transition weight. The delimiter itself starts the answer phase. By default the three phase means receive 49.5% for thinking, 49.5% for answering and 1% for closing. Set `--transition-alpha F` in [0, 1] or use `--adaptive-alpha` to bisect the surrogate loss gap and take the largest layer threshold. If no close occurs, every supervised position has equal weight.
- Temper ranks by native router score, including selection bias where applicable. It builds centered Gram matrices for K + 2 experts and accumulates exact single and pair deletion losses in FP64. A symmetric Jacobi solve supplies the minimum PSD shift. Accelerated projected gradient enforces the deletion budget and box constraints. The M smallest relaxed deletion scores survive.
- Greedy swaps use exact rerouting and renormalization on a deterministic sample. `--swap-samples N` defaults to 128 ordinary positions per layer plus all closes and transitions. Gram prefixes grow on demand. Refinement stops when no exchange lowers the sampled loss by more than 1e−12. Use `--no-swaps` to keep the rounded solution.
- Optional labeled `--retain` rows measure NLL before and after pruning. The JSON report also compares mean squared routed-output distance on these held-out inputs against independent calibration frequency and REAP rankings. REAP sums each active expert’s output norm times its normalized gate. All three use the same unpruned inputs, uniform held-out weights and Eq. 1 normalization, before fixed output gain. These are local reconstruction measurements. Evaluate downstream tasks separately.

The exporter slices router rows, selection biases, expert banks and their scales and offsets in original ID order. FP32, FP16, BF16, MLX affine Q4/Q8 and per-expert NVFP4 records retain their original bytes. Uniform exports update the standard expert count. Partial exports also store `temper_experts_per_layer` in the text config so Temper can load untouched layers at their original widths. Other runtimes need support for mixed widths. Every prune export reloads the staged model and checks tensor bytes, tokenizer and finite logits, even without `--verify`. With `--force`, the atomic swap leaves the previous directory at the reported backup path.

### Pruning checks

Run `python3 tests/purge_reference.py` from the repository root. The standard-library reference compares native Blood output with direct FP64 mixtures. Across 7 single and 21 paired deletions the maximum absolute error was 6.66133814775e−16. The KKT exchange gap was 3.10471093279e−12. Greedy search reduced the direct loss from 1.555164202397937 to 1.064813700944771 with maximum discrepancy 8.881784197e−16. The adaptive threshold differed from the analytic value by 5.1999068551e−8 after 24 bisections.

| Synthetic bank | Retained bytes | Max absolute replay error vs FP64 |
| --- | --- | ---: |
| FP32 | Identical | 5.39783886686e−9 |
| FP16 | Identical | 4.20483615982e−9 |
| BF16 | Identical | 5.07896869614e−9 |
| MLX Q4 | Identical | 2.12647734664e−9 |
| MLX Q8 | Identical | 1.85880817682e−9 |

### M4 Max Inkling results

The commands above used Inkling-2-Mini-MLX-4bit (NVFP4), keeping 64 of 128 experts in layers 0 and 1 with K = 8. Four fit prompts contributed 35 thinking, 43 answer and 4 closing positions per layer. All 82 fit positions participated in swaps. The plan and verified export agreed on the payload change from 17,265,666,048 to 16,691,765,248 bytes. An independent check of the four shards found 1,627 tensors and byte-exact retained records across all 22 sliced tensors. The staged reload produced finite logits.

| Layer | Fit loss before swaps | Fit loss after swaps | Held-out PURGE | Held-out frequency | Held-out REAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.09399737875042476 | 0.08945442951951392 | 0.20821077119985879 | 0.16749209656633693 | 0.17083927541455637 |
| 1 | 0.11486109460469543 | 0.1111050158058779 | 0.2524817502564231 | 0.28657684588221993 | 0.3355721201733265 |
| Mean | | | 0.23034626072814096 | 0.22703447122427844 | 0.2532056977939414 |

Lower error is better. PURGE improved the fit loss in both layers. On 45 held-out positions from two different prompts it beat both baselines in layer 1 and trailed both in layer 0. The mean beat REAP and trailed frequency. End-to-end retain NLL rose from 2.586950182809686 to 2.641038673127376 nats per token. The largest absolute row change was 0.06288482493043412. This small arithmetic sample checks the implementation and does not establish a general quality advantage.

## What goes into the contrast

Supply JSONL with `text`, `prompt` and `completion`, or chat `messages`. Pair the same tasks across conditions, especially for reasoning versus direct answers. The collector averages post-block residuals at the positions predicting supervised tokens, then gives each example equal weight. A prompt alone contributes its last position. Forget and retain rows always require labels. Split long rows in advance. The command refuses truncation, non-unit row weights and empty sets.

Layer indices start at zero. Ranges include both ends. The default is `all`. At rank one each layer uses its own difference of means. Higher ranks use right singular vectors of row-aligned differences, so the two files must have the same number of rows. Small problems use Jacobi SVD. Large problems use a deterministic randomized range finder followed by Jacobi SVD.

For an orthonormal basis `U`, the update is `W ← W − α U (Uᵀ W)`. The default `α = 1` removes that component. `--preserve-norm` rescales each projected matrix to its original Frobenius norm. Selected writers preserve their F16, BF16 or F32 dtype. Packed writers expand to F32. Use `--dtype f32|bf16|f16` to override the writer dtype. Separate routed down projections are processed expert by expert. Native packed expert banks without standalone writer tensors stay frozen. Fuse adapters first.

## Controls and publication

`thinkingless` writes its orthogonal control axes to `temper_control.json` in layer order. `--control-out` keeps a separate control checkpoint. The random directions are deterministic and the actual update norm is matched per matrix. Temper checks both directional and stored FP32 update cosines and the relative update-norm difference against `10⁻⁴`. Stored F16 and BF16 updates allow 1% and 5% respectively for rounding. Budget space for two staged models when using controls.

`lobotomize` removes the leading retain directions from the forget contrast and re-orthogonalizes it. The retain rank defaults to one. The control is also orthogonal to the protected space. Temper reloads both candidates, even without `--verify`, and requires both checks below.

1. The token-weighted forget NLL increase must be positive, reach `--min-drop` and strictly beat the equal-norm control.
2. The absolute change in mean NLL for **every** retain example must stay within `--max-retain-delta`.

Defaults are 0.01 and 0.05 nats per target token. Other modes can report canary drift with `--retain`. The gates measure the supplied examples, which also contribute to the directions. Use independent held-out evaluations before drawing conclusions about generalization, reasoning behavior or forgetting.

Exports stage beside the destination. A failed gate leaves the prior checkpoint intact. On macOS `--force` swaps directories and keeps the previous output at the reported backup path. Primary and control renames are individually atomic. If the second fails, Temper rolls back the first.
