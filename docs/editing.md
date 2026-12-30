# Weight-space editing

`temper edit` reads a local safetensors checkpoint on CPU and publishes a standalone model. Start with `--plan` to check the data, selected layers, writer names and output tensor bytes. Use `--verify` to reload the staged model, check the tokenizer and frozen tensors, and probe for finite logits.

```sh
temper edit abliterate ./model --positive pos.jsonl --negative neg.jsonl \
  --layers 2,4-6 --rank 2 --preserve-norm -o ./projected --plan

temper edit thinkingless ./model --thinking reasoning.jsonl --direct short.jsonl \
  --control-out ./control -o ./direct --verify --json

temper edit lobotomize ./model --forget target.jsonl --retain canaries.jsonl \
  --retain-rank 2 --alpha 0.25 --min-drop 0.01 --max-retain-delta 0.05 \
  -o ./candidate --json
```

## What goes into the contrast

Supply JSONL with `text`, `prompt` and `completion`, or chat `messages`. Pair the same tasks across conditions, especially for reasoning versus direct answers. The collector averages post-block residuals at the positions predicting supervised tokens, then gives each example equal weight. A prompt alone contributes its last position. Forget and retain rows always require labels. Split long rows in advance. The command refuses truncation, non-unit row weights and empty sets.

Layer indices start at zero. Ranges include both ends. The default is `all`. At rank one each layer uses its own difference of means. Higher ranks use right singular vectors of row-aligned differences, so the two files must have the same number of rows. Small problems use Jacobi SVD. Large problems use a deterministic randomized range finder followed by Jacobi SVD.

For an orthonormal basis `U`, the update is `W ← W − α U (Uᵀ W)`. The default `α = 1` removes that component. `--preserve-norm` rescales each projected matrix to its original Frobenius norm. Selected attention, linear-attention, convolution and MLP output weights become FP32, even with a Q4 source. Separate routed down projections are processed expert by expert. Native packed expert banks without standalone writer tensors stay frozen. Fuse adapters first.

## Controls and publication

`thinkingless` writes its orthogonal control axes to `temper_control.json` in layer order. `--control-out` keeps a separate control checkpoint. The random directions are deterministic and the actual update norm is matched per matrix. Temper checks both directional and stored FP32 update cosines and the relative update-norm difference against `10⁻⁴`. Budget space for two staged models when using controls.

`lobotomize` removes the leading retain directions from the forget contrast and re-orthogonalizes it. The retain rank defaults to one. The control is also orthogonal to the protected space. Temper reloads both candidates, even without `--verify`, and requires both checks below.

1. The token-weighted forget NLL increase must be positive, reach `--min-drop` and strictly beat the equal-norm control.
2. The absolute change in mean NLL for **every** retain example must stay within `--max-retain-delta`.

Defaults are 0.01 and 0.05 nats per target token. Other modes can report canary drift with `--retain`. The gates measure the supplied examples, which also contribute to the directions. Use independent held-out evaluations before drawing conclusions about generalization, reasoning behavior or forgetting.

Exports stage beside the destination. A failed gate leaves the prior checkpoint intact. On macOS `--force` swaps directories and keeps the previous output at the reported backup path. Primary and control renames are individually atomic. If the second fails, Temper rolls back the first.
