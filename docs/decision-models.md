# Decisions from one shared prefill

Ask several structured questions about the same state. The [native Blood reference](../src/train/decision_prefill.blood) returns a probability distribution for each question in a single packed forward pass. There is no vocabulary projection or autoregressive sampling. The design follows [Baseten's shared-state prefill](https://www.baseten.co/blog/inference-engineering-for-decision-models/).

## Run the example

```sh
blood --db .blood/build --frozen test --engine native --show-output -k "nontext decision example"
```

[The fixture](../examples/decision-multi.yaml) routes a support request, checks a deadline and scores urgency. The test maps UTF-8 bytes to IDs 0–255, separates option descriptions with ID 256 and appends readout ID 257. It fits one training case to exercise the API. Its accuracy says nothing about unseen cases. The fixture belongs to the native test. The existing `temper train --recipe decision` still uses the single-question training path.

## Use the native API

1. Choose `DecisionShape` and initialize with `decision_init(shape, seed)`. A small FP64 CPU backbone learns token embeddings, attention projections and three independent affine heads. It has no pretrained weights.
2. Encode the shared state once as IDs. For each `DecisionQuestion`, include the prompt and ordered option descriptions in `ids`. Supply a kind and an option count. A choice uses 2 through `choices` slots, binary always uses two, and a score uses 2 through `levels` ordered slots. All labels and picks are zero-based.
3. Call `decision_prefill(model, state, questions, temperature)`. Every answer includes raw logits, probabilities, the best index and the probability-weighted mean index. For a score on a 1–5 scale add one to the expected index. For binary questions read `probabilities[1]` when the second option means yes.
4. Set `label: .Some(index)` on questions to supervise. The result also contains mean NLL over those questions and one gradient in `model.weights` order. With no labels the call skips the reverse pass. Apply the gradient once for the pack.

### Why questions stay independent

At every layer the state attends bidirectionally **only to itself**. Each question attends to the whole state and its own causal prefix. The code stores only visible scores and resets each branch's positional offsets to the same state length. All questions share one projected key/value plane. On the reverse pass all question contributions reach the shared state before the preceding layer runs. The CPU reference uses Blood's `std.tasks.PoolTasks` at the call site. For sufficiently large packs it splits prefix rows and independent question blocks among up to eight workers. Each task owns its output rows. The reverse pass reduces in row order. Small packs skip task dispatch.

For state length `S` and question lengths `qᵢ`, the number of attention pairs per layer is `S² + Σ(Sqᵢ + qᵢ(qᵢ+1)/2)`. Separate evaluation repeats `S²` for each question. Only the state work receives the full question-count multiplier.

### Calibrate on held-out labels

Fit `decision_calibrate(answers, labels)` on validation data. Pass its temperature at serving time and evaluate `decision_metrics` on a separate test split. Fitting searches the convex NLL in inverse temperature, with `0.01 ≤ T ≤ 100`. The multiclass Brier score sums squared probability errors over options and averages over questions. ECE weights equal-width top-confidence bins by their observed counts. A synthetic 3-of-4 calibration case recovered `T = 2`, lowering NLL from 0.654667 to 0.562335 and Brier from 0.420 to 0.375. A fitted temperature alone cannot establish calibration on a shifted distribution.

## Frozen causal backbones

`decision_pretrained(weights, shape, state, questions, heads)` takes Qwen3.5 or tiny decoder weights, token IDs for the shared state and one `DecisionReadout` per unlabeled question. Give each readout distinct single-token options in label order and an optional positive temperature. The result uses the same `DecisionAnswer` convention as the CPU reference. Only the requested output rows are projected. There is no sampling. Fit temperatures separately on labeled calibration data.

The state retains the pretrained model's causal mask. Each question starts at the same position after the state. FlashAttention can see the shared state and the current branch's causal history. Short convolution taps read across the branch boundary into the shared prefix. DeltaNet saves the state once per head and restores it at each branch. Eligible Qwen3.5 models run all layers and option readouts in [one Metal command buffer](../src/apple/decision.blood). The fallback uses the same branch rules through the ordinary dense blocks. The API is for inference and leaves single-question CLI training unchanged.

See [held-out calibration and uneven branch latency](metal-ablation-results.md#pretrained-decisions) for a Q4 checkpoint and three questions per product review.

## M1 CPU measurements

```sh
TEMPER_WAVE7_BENCH=1 BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 \
  blood --db .blood/build --frozen test --release --engine native --show-output -k "nontext decision"
```

Eight six-token questions shared 192 state tokens, width 16 and two attention layers. The benchmark warmed both paths, alternated execution order and measured the median of nine calls per path. The FLOP count includes linear projections, QK and PV products and their two adjoints, at two FLOPs per multiply-add. It excludes bias, nonlinearities, softmax, positional encoding and allocation. Timings include the full call.

| Operation | Separate FLOPs | Packed FLOPs | Separate ms | Packed ms | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predict | 45,438,688 | 6,903,520 | 6.807417 | 0.994375 | 6.85× |
| Forward and backward | 136,316,064 | 20,710,560 | 19.257417 | 2.906625 | 6.63× |

The packed and independent logits, probabilities and losses matched exactly. Maximum absolute gradient error was 2.78e−16. Six directed perturbations changed another question's content and length with zero effect on the selected output or its gradient. A separate 19-question parallel pack with uneven lengths and partial supervision also matched independent evaluation and preserved exact isolation. All 135 parameter coordinates passed both finite-difference checks. Larger packs require memory for their visible scores and saved layer inputs. These timings apply to the small CPU reference only.
