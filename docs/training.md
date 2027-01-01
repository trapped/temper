# Training on Apple Silicon

## Golden path

Point Temper at a local checkpoint or use a registered model ID. SFT needs just the data and model.

```sh
model="$HOME/models/Qwen3.5-0.8B-4bit"
temper train examples/support.jsonl --model "$model" --plan
temper train examples/support.jsonl --model "$model"
```

`--plan` previews the job without training. `auto` marks settings Temper chose. `set` marks values from the command line or YAML, including explicit zeros. Command-line options win over the file. `--preflight` also verifies the tokenizer, label boundaries and generation budget. Use `temper train --help` for the full list of overrides.

| Recipe | Try it with a registered `qwen3.5` checkpoint |
| --- | --- |
| [SFT](../examples/sft.yaml) on support tickets | `temper train -f examples/sft.yaml --plan` |
| [DPO](../examples/dpo.yaml) on preference pairs | `temper train -f examples/dpo.yaml --plan` |
| [RLVR](../examples/rlvr.yaml) with the bundled arithmetic verifier | `temper train -f examples/rlvr.yaml --plan` |

Remove `--plan` to run. Use `--model "$model"` to switch checkpoints. The RLVR recipe runs `temper verify` as a subprocess, so put the trusted Temper executable on `PATH`.

### How automatic settings work

- **Every row counts.** When `--max-length` is omitted, Temper measures training and validation sequences after chat formatting. It includes both preference answers, all retrieval inputs and prefixes, and the completion budget for policy runs. The longest sequence sets the limit, rounded up to a multiple of 64 within the model and 8,192-token trainer limits. Oversized rows stop planning. Setting `--max-length` explicitly keeps the recipe’s truncation behavior.
- **Memory shapes the job.** Temper reserves at least 3 GiB or 20% of unified memory for macOS, whichever is larger. Checkpoint size and context length guide decoder depth, cache, accumulation and rollout parallelism. Other apps can reduce available memory. With `--adapter-from`, the starting adapter supplies the layer count unless you set it.
- **Model size and recipe set the peak learning rate.** Schedules of four or more updates default to cosine decay down to 10% of the peak. Warmup spans 10% of updates, rounded up and capped at 100. Shorter runs keep a constant rate. Policy recipes use one accumulation step. The tiny test model keeps its fixed defaults with a 512-token minimum automatic length.
- **Resume keeps saved settings.** To repeat a new plan, export its resolved YAML. In `--plan --json`, inspect `.data.config` for values and `.data.defaults` for `sources`, `reason`, `uma_gib`, `checkpoint_mib` and `lengths`. When measured, `lengths` reports the row count, 95th percentile and maximum in tokens.

```sh
temper train examples/support.jsonl --model "$model" --plan --yaml > resolved.yaml
temper train -f resolved.yaml --preflight
```

Without a tokenizer, an offline preview labels the 8,192-token ceiling and leaves `lengths` empty. Re-run the plan with the checkpoint present before saving a recipe. See [remote training](remote.md) for worker-side checks.

## Classify support tickets

The [support dataset](../examples/support.jsonl) pairs short requests with `orders`, `billing`, or `technical`. This example starts from the 4-bit Qwen3.5-0.8B checkpoint. The first command shows the download size. The second downloads the model.

```sh
temper models pull qwen3.5 --quantization q4 --plan
temper models pull qwen3.5 --quantization q4 --max-download-gb 1
temper train -f examples/sft.yaml --name tickets
temper eval tickets --metric exact --baseline base --max-tokens 8
temper infer tickets "My card was charged twice." --max-tokens 8
```

The validation split has only three examples. Use it to check the workflow. For an estimate of classification quality, collect a larger held-out set. To try the trained adapter interactively, run `temper chat tickets`. See [export and fusion](usage.md#export-and-fuse) to use it elsewhere.

## Fine-tune LFM3

Use a local [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) directory or run `temper models pull LFM3-1.7B`. The default is BF16. Add `--quantization q4` for the MLX OptiQ checkpoint with mixed four-bit and eight-bit affine projections. See the [LFM Open License notice](../NOTICE.md).

```sh
m="$HOME/models/LFM3-1.7B"
temper train examples/support.jsonl --name lfm-tickets --model "$m" \
  --device metal --num-layers 4 --rank 4 --lora-scale 2 --grad-checkpoint \
  --thinking off --mask-prompt --learning-rate 0.0004 --iters 8
temper infer lfm-tickets "My order hasn't arrived." --thinking off --max-tokens 8
temper fuse lfm-tickets -o ./lfm-tickets-fused
```

The last four layers span all three operators. Layer 20 uses a 256-token window, layers 21 and 23 use a causal width-seven convolution and layer 22 uses full attention with partial RoPE. The default selection trains 26 projections. Use `--target-modules` with these suffixes to narrow it.

| Block | LoRA targets |
| --- | --- |
| Attention | `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`, `self_attn.gate_proj` (one sigmoid gate per head) |
| Short convolution | `conv.in_proj`, `conv.out_proj` |
| SwiGLU in every layer | `feed_forward.w1` (gate), `feed_forward.w3` (up), `feed_forward.w2` (down) |

LFM3 defaults to thinking on. Generation begins after `<think>`, or after `<think></think>` with `--thinking off`. The template retains explicit reasoning after the last user turn and strips older reasoning. The assistant mask includes the answer, `<|im_end|>` (124900) and the following newline. The stop ID ends decoding. Structured calls use `<tool_call>` and results use `<tool_response>`. Temper returns proposed calls to the client without executing them. [Examples](../tests/fixtures/lfm3.jsonl) cover tool arguments, grouped responses and deferred tool declarations.

## Train a LoopRes decoder

Start from [a converted checkpoint](editing.md#add-recurrent-depth-with-loopres). Train on demonstrations first. This example selects every physical LFM3 layer and reuses the same factors on each visit.

```sh
temper eval ./loop -d held.jsonl --metric loss --device metal --json
temper train demos.jsonl --name loop-sft --model ./loop --recipe sft \
  --num-layers 24 --rank 4 --mask-prompt --learning-rate 0.0001 --device metal
temper eval loop-sft -d held.jsonl --metric loss --device metal --baseline base --json
temper fuse loop-sft -o ./adapted
```

Use `--device cpu` on Linux. LoRA and `--dense` update the selected projections and the routing vectors. The adapter stores a dense `loopres.delta` alongside the projection updates. Read it with Temper or fuse before the next stage. Training recomputes each sublayer and accumulates gradients through every pass, including the paths through the partial sums and the normalized inputs. Each physical scale receives contributions from all passes.

For full-parameter updates on unquantized LFM3, plain transformer or unfolded Qwen3.5 weights, use `temper train demos.jsonl --model ./loop --recipe pretrain --mask-prompt --device cpu`. With a looped model this snapshots and loads the converted tensors, including the embeddings, norms and filters. It uses the full decoder optimizer and exports standalone weights. Budget space for a checkpoint copy, FP32 parameters, gradients, optimizer state and activation checkpoints. Ordinary config-only pretraining retains random initialization.

Loss evaluation reports `result.pass_activations`, `activation_positions` and, with at least three passes and nonzero A₁, `a3_over_a1`. Each Aₛ is the mean over input positions of `norm(B_s1 + B_s2) / norm(h)` before the coda, with h the prelude output ([Eq. 17](https://arxiv.org/pdf/2612.44397v1#page=21)). Compare identical prefixes before and after training. A₃/A₁ above one means the third pass has larger mean magnitude. Crossing one depends on the checkpoint, data and training duration.

### Offline tilted-target DOPD

```sh
temper distill train block.jsonl --model ./adapted --loss dopd --plan
temper distill train block.jsonl --model ./adapted --loss dopd --iters 200 \
  --batch-size 2 --learning-rate 0.00001 --device metal --adapter-path ./stage2
temper infer ./adapted "What is 23 times 17?" --adapter ./stage2 --max-tokens 32
```

Supply one student rollout per line. Use the same tokenizer and vocabulary for student and anchors. Each zero-based `position` ends the prefix predicting the next ID. Include only supervised predictions in increasing order. Here the prefix `[1,2]` predicted token 3.

```json
{"ids":[1,2,3],"targets":[{"position":1,"top_ids":[3,7,9,12,1,18,4,0,6,8,2,10,5,11,14,13],"b":[0.12,0.10,0.08,0.07,0.06,0.05,0.04,0.04,0.03,0.03,0.03,0.03,0.02,0.02,0.02,0.02],"log_t_plus":[-2,-3,-3,-3,-3,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4],"log_t_minus":[-3,-3,-3,-3,-3,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4]}]}
```

- Store the generating student's 16 highest probabilities in descending order, without renormalizing them. Align both teachers' natural log probabilities with those IDs. Alternatively omit `top_ids` and supply full vocabulary vectors in token ID order. Temper then selects the student's top 16. With a single teacher omit `log_t_minus` to use the frozen student's log probability as the reference.
- Temper groups all other tokens into one tail of mass `1 − m_b`, where `m_b = sum(b[top_ids])`. The tail has zero reward. With `r = log_t_plus − log_t_minus`, the target is proportional to `b exp(r/2)` over all 17 outcomes. The per-position loss is `sum(b (log p − log q)^2) / m_b` ([Eqs. 3–4](https://arxiv.org/pdf/2612.44397v1#page=4)). Omitted logits receive gradients via their conditional probabilities in the tail.
- One invocation holds the block in memory and keeps its targets fixed across updates. Refresh rollouts and teacher scores between blocks. Use `--dense` to publish merged projections directly. Metal runs decoder projections and their adjoints on the GPU. The FP32 residual reads and FP64 loss reductions run on the host.

Run `blood --db .blood/build --frozen test --engine native -k ReDAPT` for the conversion, cache, training and reload checks. A separate scalar FP64 forward checks every coordinate of a small hybrid LFM3, both LoRA factors and all routing parameters at two perturbation radii. CPU and Metal tests enforce 1% relative error on each tensor for the first pair and fitted slope, and check individual DOPD logits including the tail.

## Decoder updates

The pretrained model is read-only. Temper trains a suffix of the physical decoder layers. Set `--num-layers N` to choose its depth. `--target-modules all` selects the supported projections. For a smaller job use `--target-modules q,v,o` or an explicit suffix list such as `self_attn.q_proj,mlp.down_proj`. A missing selector fails planning when the checkpoint is available.

- Dense attention uses query, key, value and output projections. Muse, Inkling and Neutrino also have an attention gate. The feed-forward updates cover gate, up and down projections.
- A Qwen linear attention block has a fused QKV projection. Selecting q, k or v selects that whole projection. Selecting all includes its z, a and b projections as well as output.
- Routed experts use one set of low-rank weights per layer and projection, shared among the selected experts. Gradients sum over dispatches and repeated loop visits. Qwen4 also trains projections in its shared expert. Temper’s `mlp.switch_mlp.*` factors are two-dimensional. MLX-LM’s per-expert `SwitchLinear` adapters have an extra expert dimension. Use `temper fuse` for a standalone checkpoint when moving a shared adapter to another runtime.
- The vocabulary projection stays frozen. Its input derivative propagates the language loss through the final normalization, residuals, attention and feed-forward blocks. Layer input checkpoints replace retained intermediate activations. Backward recomputes each block with its original dropout mask. Only activations **below** the first trainable layer can enter the reusable prefix cache. `--cache-mib 0` disables keeping those between examples.

For rank `r` the update is `W x + (alpha / r) B A dropout(x)`. A is initialized randomly and B starts at zero. `--lora-alpha` specifies the numerator. `--lora-scale` and the MLX-LM field `lora_parameters.scale` specify the final multiplier. Pick one convention. These are identical settings.

```sh
temper train examples/reasoning.jsonl --model "$m" --num-layers 16 --rank 16 --lora-alpha 320 --plan
temper train examples/reasoning.jsonl --model "$m" --num-layers 16 --rank 16 --lora-scale 20 --plan
```

The exported MLX configuration stores 20 in this example. PEFT stores 320. `--dense` trains a full additive matrix on each selected projection. Both modes cap the total at 250 million trainable coefficients. Account for parameters, gradients, two AdamW moments, activation memory and checkpoints when sizing the run.

## Input and supervision

Use UTF-8 JSON Lines. Blank lines are ignored. A positive numeric `weight` up to 10,000 is optional. Pass a filename, a saved version like `support@2`, `-` for stdin or a directory containing `train.jsonl` and optionally `valid.jsonl`.

| Recipe | Fields and objective |
| --- | --- |
| `sft` | `messages` ending in an assistant answer, `prompt` and `completion` with optional `system`, or a `text` sequence. Weighted next-token cross entropy. |
| `cpt` | A `text` field in every row. Train on all next-token labels. |
| `decision` | A JSON `state`, optional `questions` and an `expected_output` value. Learn the serialized answer. |
| `dpo` | `prompt`, `chosen` and `rejected` strings. Preference loss relative to the frozen base with `--beta` and zero adapter dropout. |
| `simpo` | The same preference pairs as DPO. Compare mean completion log probabilities with a margin of 0.5 before scaling by `--beta`. No reference model is needed. |
| `distill` | `prompt` or `messages` ending before the reply. The student samples completions and minimizes reverse KL against a frozen `--teacher MODEL_OR_DIR` with the same tokenizer. Use `teacher:` in YAML. See [the online shortcut and offline cache](posttrain-multipliers.md#offline-teacher-cache). |
| `embedding` | `query`, `positive`, optional `negatives`. Contrastive learning with in-batch and explicit negatives. |
| `router` | Multiple traces for each prompt with model ID, quality and cost. Learn a choice among candidate models. |
| `grpo` or `rlvr` | `prompt` or `messages` ending before the reply. Generate a group, run a deterministic checker and train against relative reward. |

For a supervised reasoning example, use the [complete fixture](../examples/reasoning.jsonl). Put the answer in `content` and the reasoning in `reasoning_content`. Use `--thinking on|off` to select the generation protocol. Existing reasoning is preserved in the example. Prompt masking is on by default for chat. `--no-mask-prompt` includes prompt labels as well.

On Metal, LFM3, Qwen3.5 and Muse can pack short SFT and CPT rows within a LoRA microbatch. Rows must have equal weights and zero adapter dropout. Each document starts with fresh positions, attention and recurrent state. Packing preserves the label masks, weighted token divisor and optimizer schedule. Each pack fits within `--max-length` and 1,024 tokens. Temper keeps separate rows when packing would exceed the supported Metal limits or prevent frozen prefix reuse across epochs.

Muse combines the Meta identity, optional date, user instructions, reasoning strength and recipient list in a single system turn. With prompt masking the first answer header through `<|start|>assistant` is context. The first target token starts the recipient. A reasoning response has this structure.

```text
<|start|>assistant to=self<|message|>Two pairs.<|eom|><|start|>assistant to=user<|message|>Four.<|eot|>
```

`<|eom|>` closes a recipient message. Generation continues until the final `<|eot|>` or end of text. Inkling and Neutrino separate `<|content_thinking|>` and `<|content_text|>` blocks and stop at `<|content_model_end_sampling|>`. JSON inference and streaming chat responses separate the reasoning field from the answer. Muse defaults to the current UTC date. Pin `--current-date YYYY-MM-DD` for comparisons or use `none` to omit it. See [the token fixtures](../tests/fixtures/README.md).

For Muse, Inkling and Neutrino, `--reasoning-effort` accepts `none`, `low`, `medium`, `high`, `xhigh` or `max`. Inkling and Neutrino also accept `minimal`. These levels map to different values in each template. The CLI checks calendar dates, including leap days, before planning a run or evaluating a model.

## Recipes, schedules and checkpoint selection

[The Muse example](../examples/muse-sft.yaml) uses MLX-LM YAML. File options can be overridden on the command line. Existing input paths are looked up in the working directory, beside the file and one directory above it. A direct dataset argument overrides a recipe's training input. Set `--eval-dataset` or `--eval-split` explicitly to override validation.

```sh
recipe=examples/muse-sft.yaml
temper train -f "$recipe" --preflight --json
temper train -f "$recipe" --name arithmetic --adapter-path ./arithmetic-adapter
temper runs get arithmetic --yaml > .build/replay.yaml
temper runs plan -f .build/replay.yaml
```

Suppress a recipe's output path with `--adapter-path none`. Directory publication refuses an existing destination.

- `--eval-split` holds out the tail before shuffling. `--eval-dataset` supplies an independent split. The final step evaluates as well as scheduled `--eval-every` intervals. `--val-batches` can cap validation work.
- In Temper, `--iters` counts optimizer updates. `--epochs` instead counts passes over the training split and flushes the last partial group. `--max-steps` caps updates in both modes. Accumulation can span epoch boundaries. The trainer averages independently normalized microbatch gradients and then applies global gradient clipping.
- With `iters: 120` and `grad_accumulation_steps: 4`, Temper feeds 480 microbatches to AdamW. `steps_per_eval: 30` and `save_every: 30` act after updates 30, 60, 90 and 120. `steps_per_report` uses that same clock. Metrics include both `optimizer_step` and the cumulative `microbatch` count. GRPO uses a rollout round as its outer step and reports inner updates separately.
- Cosine `arguments: [2.0e-5, 120, 2.0e-6]` sets the peak, total update horizon **including warmup**, and minimum. With `warmup: 12` and `warmup_init: 1.0e-6` the first update uses 1e-6, update 13 uses 2e-5 and update 120 uses 2e-6. A shorter smoke run stops at its position on this schedule.
- `--schedule wsd` warms up, holds the peak learning rate and decays to the minimum along a cosine curve over the final 20% of updates. A longer warmup shortens the decay.
- The YAML field names follow MLX-LM. Check the clock before transferring recipes. The [upstream trainer](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py) counts batches in its outer loop. To reproduce a historical Temper job of eight microbatches with accumulation four, set `iters: 2` and divide the old reporting, evaluation and save intervals by four when divisible.
- The best validation loss wins, or the highest validation reward for RLVR. A new best is checkpointed even between periodic saves. With no evaluation split, the final step is exported. Run metrics retain the final values. `temper artifacts get RUN` shows which step was promoted.
- `--adapter-from RUN_OR_DIR` starts a new optimizer from compatible decoder matrices. Keep the model, rank, scale, layers and projections consistent. This is the warm-start path from SFT into policy training.
- `temper runs resume RUN --step N --epochs E` resumes into a new run at a saved step. Omit `--step` to use the newest checkpoint. Increase the total epochs or iterations to extend a completed job. Temper checks dataset and checkpoint hashes and restores optimizer moments, pending accumulation, random state and prior validation winners. When cancellation interrupts an accumulation group, default resume includes completed microbatches of that group. Explicit `--step` selects a complete checkpoint. Jobs saved under the old microbatch clock retain it on resume.

### Pretrain a hybrid decoder

For `--recipe pretrain`, put the decoder settings in the model directory's
`config.json` alongside the matching `tokenizer.json`. This example uses the
8,192-entry SuperBPE vocabulary and the [FineWeb-Edu recipe](compute-multipliers.md#river-1-ablations-on-m4-max).
In each group of four layers the first three attend to the last 32 positions,
including the current token. The fourth attends to the entire causal prefix.
All eight layers use RoPE.

```json
{
  "model_type": "transformer",
  "hidden_size": 512,
  "intermediate_size": 1408,
  "num_hidden_layers": 8,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "head_dim": 128,
  "max_position_embeddings": 4097,
  "tie_word_embeddings": false,
  "vocab_size": 8192,
  "rope_theta": 1000000,
  "rms_norm_eps": 1e-06,
  "block_attnres": true,
  "depth_stacking": true,
  "polar_express": true,
  "head_polar_steps": 3,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention"
  ],
  "sliding_window": 32
}
```

`head_polar_steps` takes 3 or 6 for per-head Polar Express on Q, K, V and O
in plain transformers. Omit it or use 0 for ordinary matrix updates.
`polar_express` still controls the other Muon matrices. These optimizer
settings are saved for resume and omitted from the inference export.
The attention layout stays in the export. For depth stacking, both
halves of the decoder must have the same layer types.

To use [MuonEq-C](compute-multipliers.md#muoneq-on-m4-max), add
`"muon_eq_columns": true` to this training configuration. The default is
false. This normalizes each input column of the Nesterov direction
before Muon orthogonalization, independently per attention head.
The setting persists for resume and is omitted from inference exports.
It improved validation BPB on both seeds with the hybrid layout.
With all-global PE3 it still triggered the spike guard.

Training used `--max-length 513` for 512 predicted tokens. The larger
serving limit permits testing 4,096 positions with the same weights.
With global attention in all eight layers, the three-step per-head option
triggered the gradient spike guard on seed 42. The hybrid layout above
completed the same training schedule.

Dense pretraining checks the joint gradient norm after accumulation and
normalization, before clipping. A nonfinite norm or a spike stops the run
before the optimizer changes weights or moments. The last saved checkpoint
retains the health history, so an unchanged replay can hit the same spike.

### Use a Muse adapter

The [16-layer recipe](../examples/muse-sft.yaml) exercises eight AdamW updates over 32 microbatches. It uses the same example for both splits to check optimization. Use distinct files for training and evaluation when measuring quality. After the `arithmetic` run above, inspect the prompt mask and test the exported adapter before merging it.

```sh
m="$HOME/models/Muse-Glimmer-1.5-30B-MLX-4bit"
temper datasets tokenize examples/reasoning.jsonl --model "$m" \
  --thinking on --mask-prompt --current-date 2026-02-28 --json
temper infer "$m" "Say hello" --adapter ./arithmetic-adapter --max-tokens 128 --json
temper fuse arithmetic --plan
temper fuse arithmetic -o ./muse-merged
```

If FP16 promotion would add more than 2 GiB, the default keeps the source layout. See [checking a large Q4 export](validation.md#checking-a-large-q4-export) for an independent comparison.

## GRPO with deterministic verification

For a frozen vocabulary on Metal, one command buffer computes logits, the clipped PPO objective, the sampled KL penalty and the gradient back to the decoder. Each prediction returns eight FP32 statistics alongside its input gradient. The penalty uses a series near equal log probabilities to retain small policy changes. A fresh rollout sets the behavior ratio to exactly one.

Inspect generation prompts with `temper datasets tokenize examples/rlvr.jsonl --model qwen3.5 --recipe rlvr --json`. This only renders the input. The mask is false for every token, including previous assistant turns, and `first_label` equals the prompt length. Training and evaluation require a verifier.

```sh
temper train examples/rlvr.jsonl --name arithmetic --model qwen3.5 --device metal \
  --recipe rlvr --group-size 4 --max-new-tokens 64 --temperature 1 \
  --num-layers 2 --rank 4 --learning-rate 0.00005 --policy-steps 2 \
  --verifier "$(command -v temper)" --verifier-args '["verify"]'
temper runs metrics arithmetic --json
temper eval arithmetic --dataset examples/rlvr.jsonl --metric reward \
  --verifier "$(command -v temper)" --verifier-args '["verify"]'
```

`temper verify` reads the original row's `ground_truth` and `verifier_type`. It understands `exact_int`, `exact_str`, `exact_choice` and `numeric_tol` with a numeric `tolerance` or `tolerance_or_rule` such as `abs_err <= 1e-4`. It can extract boxed answers. It does not evaluate arbitrary expressions. Try it directly.

```sh
echo '{"record":{"ground_truth":"42","verifier_type":"exact_int"},"completion":"42"}' | temper verify
```

For a project-specific command pass `--verifier /usr/bin/python3 --verifier-args '["/absolute/path/check.py"]'` or `--verifier '["/absolute/path/check","--mode","strict"]'`. The executable runs once per answer without a shell. Only use trusted programs. Each receives one JSON object followed by a newline and EOF on stdin.

```json
{
  "record": {"prompt":"6 times 7?", "ground_truth":"42", "verifier_type":"exact_int"},
  "prompt": "6 times 7?",
  "completion": "42",
  "reasoning_content": "",
  "token_ids": [52, 50, 257],
  "finish_reason": "stop"
}
```

The example uses the tiny byte tokenizer. `record` is the full original row. `token_ids` includes generated structural and stop tokens. `finish_reason` is `stop` or `length`. Write a single finite number or `{"reward": 1.0}` on stdout and exit zero. The absolute reward limit is one million. The default timeout is 30 seconds. Requests are limited to 4 MiB and replies to 64 KiB. Invalid replies, failed commands and timeouts fail the run. The server operator controls the executable on remote jobs.

Temper subtracts `n / (64 + n)` from the reward when an answer of `n` tokens hits the length limit without a stop token. Each answer's advantage is its resulting reward minus the prompt group's mean. Tied groups skip replay. Metrics report the prompt counts in `active` and `skipped_tied`.

The policy loss uses all weighted completion tokens from active groups as its divisor. Temper samples from the full temperature-scaled distribution, keeps the behavior policy fixed for the group and applies a sampled KL penalty against the frozen model. The clipping interval runs from `1 − epsilon` to `1 + 1.4 × epsilon`. The default `--clip-epsilon 0.2` gives 0.80 to 1.28. `--grpo-beta` defaults to 0.02. On an all-tied round the AdamW state stays unchanged. `policy_updates` counts actual updates. One public step covers the whole group batch.

For Muse on Metal, `--rollout-batch-size 4` shares prompt storage across four independent GPU continuations. When a group fits in one batch, Temper processes its prompt in chunks of up to 512 tokens and writes each chunk directly into the shared GPU key and value cache. Full and sliding attention use absolute positions across chunk boundaries. The same cache works for ordinary Muse generation when the prompt and requested continuations fit the device memory budget. Larger groups are split. Other decoders, or contexts outside the memory budget, sample sequentially. Widths 1 through 4 reserve identical seeded draws per answer, including slots after an early stop. Width 0 restores the older variable-length random stream. See [the sampling checks](validation.md#parallel-policy-sampling).

For grouped Muse sampling with capped logits, Metal reports upper and lower bounds on the probability mass of each block of 256 tokens. When the bounds place a draw inside one block, Temper reads that block and checks whether the bounds determine a single token. If the result is ambiguous or the temperature is outside the supported range, Temper reads the whole row and applies the ordinary categorical sampler to the same random draw. No candidate is removed from the distribution.

When the entire prompt group fits the cache budget, Metal saves the input of Muse's first trainable layer during sampling. Each policy step reruns all trainable layers and differentiates them using these inputs. On eligible Muse batches, Metal sums each factor gradient in answer order and transfers it to AdamW once per update. The same accumulation works for supervised microbatches. Cancellation flushes partial sums into the saved optimizer state. If an example exceeds the GPU budget, Temper flushes the sums before switching to split replay. Set `--cache-mib 0` to recompute the lower layers from the complete sequence instead. Different matrix tile shapes can produce small floating-point differences. The reference and live policies share only frozen layers. When both policies have identical weights, the first likelihood pass supplies both sets of probabilities.

### BodyWash for RLVR and GRPO

Add `--bodywash` to a new policy run on CPU or Metal. Without it, Temper uses the existing AdamW path. The [BodyWash report](https://youjiacheng.github.io/bodywash-report/) describes the matrix filter and the [reference implementation](https://github.com/zyc00/bodywash) covers the vector case.

```sh
temper train -f examples/rlvr.yaml --name arithmetic-wash --device metal \
  --bodywash --bodywash-mode keep-one --bodywash-kappa 0.5
```

| Option | Default | Effect |
| --- | --- | --- |
| `--bodywash` | off | Separate positive and negative advantage gradients before the optimizer step. |
| `--bodywash-mode` | `keep-one` | On conflicting directions keep the positive stream, discard both with `drop-both`, or sum both with `keep-both` before the polar step. |
| `--bodywash-kappa` | `0.5` | Scale the post-polar weight on conflicting directions. Accepts 0 through 1. Zero removes them completely. |
| `--bodywash-length-weight` | `0` | A positive value enables a third stream and selects nested keep-one for both filters. |

One backward pass per answer supplies all buckets. Active groups share the weighted token divisor and a joint gradient norm for clipping. Each stream has a separate momentum average with decay 0.9. The host computes the symmetric cross-Gram matrix and its eigensystem in FP64 with cyclic Jacobi rotations on the smaller dimension of each factor. Temper runs its Muon polar iteration on the selected backend, then attenuates conflicting directions by `kappa × max(0, 1 + cosine)`. Cooperative directions keep full weight. The vector and indexed-row AdamW rule uses the sum of squared stream gradients for its second moment. Frozen base parameters stay frozen.

For length weighting, the auxiliary advantage is `weight × (group mean length − answer length) / max_new_tokens`, counting only generated labels. For nonzero accuracy advantage, the length bucket reweights the same trajectory gradient by the ratio of auxiliary to accuracy advantage. This shares the accuracy clipping mask and any sampled KL contribution. A neutral answer can contribute only to length. Tied groups still skip replay. The outer filter admits length directions that cooperate with the accuracy update. Only the inner filter attenuates the result after the single polar step.

On eligible Metal runs, consecutive answers of the same sign share one gradient readback. Length weighting needs a readback per answer. Allow extra memory for the buckets and momentum averages. YAML uses `bodywash: true`, `bodywash_mode`, `bodywash_kappa` and `bodywash_length_weight`. Use `temper train --resume RUN` with the usual extended training budget. The saved plan restores the settings and the checkpoint restores all stream averages and the inner update count.

### Warm-starting RLVR from SFT

`--kl-ref initial` is the default for new policy runs. With `--adapter-from RUN_OR_DIRECTORY`, Temper freezes the starting adapter for the entire job. Without an adapter the initial policy is the base model. Use `--kl-ref base` to regularize toward the unadapted model explicitly. YAML accepts `kl_ref: initial` at the top level or inside `policy`. The HTTP field is `config.policy.kl_ref`.

```sh
temper train examples/reasoning.jsonl --name seed-sft --model qwen3.5 --device metal \
  --num-layers 2 --rank 8 --lora-scale 2 --epochs 2
temper train examples/rlvr.jsonl --recipe rlvr --adapter-from seed-sft \
  --model qwen3.5 --device metal --num-layers 2 --rank 8 --lora-scale 2 \
  --lora-dropout 0 --kl-ref initial --grpo-beta 0.04 --policy-steps 2 \
  --learning-rate 0.00001 --verifier "$(command -v temper)" --verifier-args '["verify"]'
```

Match the supervised model, layer selection, rank and scale. Set dropout to zero for policy training. The behavior policy is fixed for one rollout group and refreshed for the next. The KL reference stays fixed across groups, updates and resumes.

- `kl_before_update` measures the sampled KL before the first inner update of the current rollout batch. It is zero at the start of a new run with `initial`. `kl` averages over all inner updates and can be positive in the first batch.
- `rollout_sha256` in the metrics contains one checksum per sampled response in batch order. Each digest covers the verifier's compact JSON array of token IDs, including the stop token if sampled. This lets you compare the draws between a control run and a resumed or optimized run.
- When KL is enabled, Temper snapshots a warm-start reference under `reference/` in each private run directory. Its SHA-256 appears in the run, plan and checkpoint. Resume checks the snapshot and copies it into the new run. Moving the original SFT export is safe.
- `--grpo-beta 0` skips the snapshot and reference pass. Resuming a run created before the option existed retains its original base reference. Start a new run from the SFT adapter to select the initial reference.

## Retrieval and routing

```sh
temper train examples/retrieval.jsonl --recipe embedding --name search \
  --model test/tiny-qwen3 --pool mean --matryoshka-dims 24,48 --batch-size 3 --epochs 4
temper embed search "Where is my order?" --input-type query --dimensions 24 --json
temper eval search --metric retrieval --dataset examples/retrieval.jsonl --dimensions 24

temper train examples/router.jsonl --recipe router --name choose \
  --model test/tiny-qwen3 --rubric resolved --epochs 4
temper route choose "Find an invoice" --min-confidence 0.6
temper eval choose --metric router --dataset examples/router.jsonl --baseline base
```

Retrieval supports mean, last and first-token pooling, query and document prefixes, normalized vectors, Recall@1 and mean reciprocal rank. The routing trainer groups candidate traces by prompt before splitting, removes each candidate answer from the input and selects the cheapest candidate within `--max-quality-drop` of the highest observed quality. Provide `--candidates` and `--fallback` to pin the candidate order and fallback model. The routing decision returns a model name. The caller chooses how to invoke that model.
