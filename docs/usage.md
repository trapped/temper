# Local workflows

`temper` uses the directory `.temper` under the current working directory. To reuse a registry and run history across projects, set `TEMPER_HOME` to an absolute path in your shell. Keep workspaces private. They contain input snapshots, saved conversations, optimizer state and generated outputs. `--home PATH` overrides the environment for a command.

Use `--json` for a single result on stdout, including errors. `temper chat --json` takes `--prompt TEXT` or piped input. Foreground `serve` and `server` return `"stopped"` on graceful shutdown. `--quiet` hides progress and keeps errors visible. Use `--progress-jsonl` on training commands for a stream of events. With `--json` the [DiLoCo coordinator](../src/dist/diloco.md) reports its listening address on stderr and reserves stdout for the final outcome. In scripts, put options before `--` to pass the remaining arguments literally.

The dashboard, inference API and training HTTP server accept connections from local processes without authentication. [Distributed workers](distributed.md) use separate credential checks. Use encrypted tunnels between hosts.

## Devices

Run `temper doctor` to check local backends. On macOS, `--device auto` prefers Metal. Choose `--device mlx` for the MLX GPU stream, `--device ane` for Core ML projections with a verified Neural Engine plan, or `--device cpu` for host kernels. Core ML controls final placement. The CPU also handles control flow and operations outside the selected accelerator path.

The trainer, tokenizer, analytical gradients, optimizer, inference engine, services and Metal compiler are written in Blood. Temper calls Metal, MLX C and Core ML through native bindings. A verifier command can bring its own runtime. Check unified memory and disk capacity before training large models or exporting fused weights.

## Models and datasets

```sh
temper models list
temper models get "$HOME/models/Neutrino-2"
temper models add Neutrino-2 "$HOME/models/Neutrino-2"
temper models pull qwen3.5 --quantization q4 --plan

temper datasets validate examples/support.jsonl
temper datasets push support examples/support.jsonl
temper datasets versions support
temper datasets preview support@1 --limit 2
temper datasets tokenize support@1 --model qwen3.5 --limit 1 --json
temper datasets download support@1 -o ./saved-support.jsonl
```

Pulls use [pinned public Hub snapshots](../src/hub/revisions.blood). Inspect the size with `--plan`, restrict uncached bytes with `--max-download-gb` or use `--offline` for existing files. Repeat an interrupted download to resume. `TEMPER_MODELS` controls the default model directory. Registration stores a location without copying the weights. For local variants, passing `--model PATH` directly uses the architecture in the checkpoint.

Use `temper datasets import hf OWNER/NAME --split train` to fetch a public JSONL-compatible split. A local push creates a version under the chosen dataset name. `temper datasets validate` checks record structure. `temper train --preflight` additionally verifies the selected tokenizer, prompt masks and model context limits.

`validate` and `inspect` check the whole dataset. Use `--limit` with `preview`, `view` or `tokenize` to limit the displayed rows. SimPO uses the DPO pair schema. Online distillation uses the RLVR prompt schema. For `--recipe embedding`, the tokenizer preview shows the query, positive and negatives separately.

In LFM3, Inkling, Neutrino and both Qwen families, a checkpoint control token quoted in assistant text or `reasoning_content` receives its native ID. The same spelling in user, system or tool input stays literal. Temper builds the training mask from message roles so quoted delimiters cannot move the prompt boundary. Inspect the IDs, `first_label` and `mask` with `temper datasets tokenize FILE --model PATH --thinking on --mask-prompt --json`.

For RLVR or GRPO on CPU or Metal, add [`--bodywash`](training.md#bodywash-for-rlvr-and-grpo) to separate positive and negative advantage gradients. The option defaults to off.

## Keep experiments organized

```sh
temper projects create support --link
temper projects current
temper train -f examples/quickstart.yaml --detach
temper runs list --project support
temper runs counts
temper runs watch support-sft
temper runs metrics support-sft --json
temper runs checkpoints support-sft
temper runs get support-sft --yaml
temper runs view support-sft --metrics
temper runs view support-sft --width 100 --height 28 --svg ./run.svg
temper runs view support-sft --metrics --svg ./chart.svg --redact
```

In the monitor, press `m` for metrics, `l` for events, `?` for help or `q` to detach. Press `c` and confirm with `y` to request cancellation. The [quickstart](../examples/quickstart.yaml) screenshot uses a placeholder identifier and start time. The best validation step supplies the adapter, and the final optimizer checkpoint remains available for resume.

For a chart you plan to share, `--redact` removes the run name, identifier, creation time, model, dataset, error details and event messages from the SVG. It keeps the recipe, hardware type, LoRA settings, progress, timings and metrics. Check those numbers and the file name before sharing. The option only applies to `--svg`. It leaves local records intact.

An explicit `--project NAME` overrides `TEMPER_PROJECT` and a linked `temper.toml`. If there are multiple projects, select one before submitting. Use `temper projects move RUN NAME` to move a run, and `temper runs list --all-projects` to search across them. Run IDs identify one job. A name resolves to the newest run by that name. `NAME@latest` picks its newest successful artifact.

`--plain` writes line-oriented progress. `temper runs view RUN` attaches even to a completed run. The chart plots training and evaluation loss, or reward for policy runs. The metrics tab includes learning rate, gradient norm, throughput and worker timings. On Metal it also includes GPU timestamps, submissions, scratch usage and transfers. In `runs metrics --json`, `metal_factor_upload` and `metal_factor_readback` give the adapter weights and gradients in bytes. They are included in `metal_upload` and `metal_readback`. The live and frozen Muse policies can each keep their own weights on the GPU. AdamW invalidates the live copy after an update. `NO_COLOR=1` disables the color palette in the interactive terminal.

`temper ui [RUN]` starts a read-only dashboard on `127.0.0.1:18786` and opens a browser. Use `--no-open` for the URL, `--port` for a different port or `temper ui --stop` to shut it down. The pages display your local runs, reports, events, models, projects, datasets and artifacts. They serve local data to clients that can reach the loopback port.

## Evaluate

```sh
temper eval support-sft --metric loss --baseline base
temper eval tickets --metric exact --baseline base --max-tokens 8 --verbose
temper evals list
```

A run with held-out data uses that snapshot by default. For a base model, a fused directory or another test set, supply `--dataset FILE`. Use `--adapter-path DIR` to evaluate an exported adapter on a base. Loss evaluation reports mean cross entropy and token statistics. Exact evaluation withholds the reference answer and generates a new reply. Reward evaluation invokes a [deterministic verifier](training.md#grpo-with-deterministic-verification). Retrieval and router runs have dedicated metrics.

`--pass-threshold` sets a maximum for loss or a minimum for higher-is-better metrics. `--max-drop` limits regression against the supplied baseline. A failed gate returns exit code 2. Invalid requests and execution failures return 1. Use `temper evals get EVAL_ID --json` to read the saved report.

## Generate and chat

```sh
temper infer qwen3.5 "What is 2 + 2?" --max-tokens 16 --stream
temper infer qwen3.5 --token-ids 9419 --raw --top-logits 5 --max-tokens 1 --json
temper chat qwen3.5
temper chat --list
temper chat --resume
temper chat tickets --ephemeral
```

Inference accepts a model name, a checkpoint directory or a finished run. Use `--adapter DIR` on a base model to load MLX or PEFT weights. `--raw` bypasses chat formatting and excludes `--system`. With `--token-ids`, omit the text prompt and `--system`. In `infer` and `chat`, `--stop TEXT` ends generation before the matching text. On `ui`, `--stop` shuts down the dashboard.

`--json` includes generated IDs, finish reason, token counts, answer and separate `reasoning_content`. Use a larger generation budget on reasoning models. `--thinking off` selects the low-effort protocol where applicable. Muse may still generate a self message.

The current text frontend accepts up to 8,192 tokens within the checkpoint context and up to 4,096 generated tokens. Greedy generation is the default. `--temperature`, `--top-p`, `--top-k`, `--seed` and `--stop` control sampling. Tool execution and multimodal payloads are unsupported.

## Serve a model

```sh
temper serve qwen3.5 --device metal --port 8000 --detach
temper ps
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name the capital of Italy."}],"stream":true,"max_tokens":24}'
temper stop --port 8000
```

`temper deploy MODEL_OR_RUN` is a detached local server. `temper serve` without `--detach` runs in the foreground. Each loopback listener holds one loaded session and processes one request at a time. Use different ports for different models. Stop an instance by port or model, and inspect its output with `temper logs MODEL`. Keep these listeners private. They have no authentication.

Supported routes include `GET /health`, `GET /v1/models` and JSON POSTs to `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings` and `/v1/route`. Use a fixed Content-Length for the request body. Chat and completion streams emit server-sent events and a final `[DONE]`. Set `stream_options.include_usage` for a final usage event. Completion requests accept a single text prompt or text chat, one completion per request. A supplied `model` must match the served ID. Read `GET /v1/models` to find it. Local checkpoint paths with directory components are represented by their catalog ID. API clients must use a loopback Host without `Origin` and `Sec-Fetch-Site` headers. `/v1/route` requires a trained router. Request embeddings as text or a list of strings with optional `dimensions` and `input_type`.

### Function calls in text chat

Muse, Inkling and Neutrino accept text parts, stored reasoning, function declarations, assistant calls and tool results. The [dialogue fixture](../tests/fixtures/dialogue.jsonl) is also a training example. Use a context of at least 1,024 tokens for that example. The argument field accepts a JSON object or a string containing one.

For HTTP chat, provide `tools` with OpenAI function definitions. Use `tool_choice: "auto"` or omit it. The server returns a completed function request in `message.tool_calls` or a streamed `delta.tool_calls` event after the argument payload is complete. It only returns structured calls for declared names. Your client decides which calls to allow, validates the arguments and supplies any result as a `tool` message with the matching `tool_call_id`. The server does not execute calls. Incomplete payloads are returned as text. Use `tool_choice: "none"` to omit the declarations. Muse can include a JSON schema instruction in the prompt using `response_format`. It does not enforce the schema during sampling.

Use `temper serve MODEL --current-date YYYY-MM-DD` to pin the date in the Muse system turn. The same setting works with `--detach`.

## Quantize a checkpoint

Start with floating-point weights when possible. Use a local model name or a directory containing `config.json` and a single or sharded safetensors checkpoint. Plan first to see the actual storage change.

```sh
temper quantize ./model -o ./model-q4 --group-size 64 --plan
temper quantize ./model -o ./model-q4 --group-size 64 --verify --json
temper infer ./model-q4 "Hello" --device cpu --max-tokens 8
temper quantize ./model -o ./model-q8 --bits 8 --dtype bf16 --verify
temper quantize ./model -o ./model-fp8 --format fp8 --verify
temper quantize ./model -o ./model-int4 --format int4 --verify
```

| Format | Codes | Parameters per group |
| --- | --- | --- |
| `mlx`, the default | 4 or 8 bits per value packed into U32 words | Scale and bias. Temper refits both by least squares and retains the grid with the lowest squared error after rounding. |
| `fp8` | Finite E4M3, safetensors `F8_E4M3` | One fitted scale starting at the absolute maximum divided by 448 |
| `int4` | Signed integers from −7 to 7, two per U8, low nibble first | One fitted scale starting at the absolute maximum divided by 7 |

`--group-size` takes 32 (default), 64 or 128 consecutive values from one row. `--dtype` selects `f16` or `bf16` for the grid parameters and restored floating-point tensors. By default Temper uses BF16 when BF16 accounts for most floating-point bytes, and F16 otherwise. The encoder checks clipped ranges down to 80% with least-squares refits and compares squared error in FP64 against the original grid. MLX affine exports use `weight`, `scales` and `biases` with an affine `quantization` block. The two symmetric block formats use `weight` and `scales` with `temper_quantization` metadata. They require a reader familiar with these layouts. Temper decodes their rows for computation.

Norms, biases, embeddings, routers and rows that cannot form full groups stay in floating point. At least one projection must fit the group size. Existing supported packed weights are decoded before conversion. Restoring a large packed embedding can **increase** the size of an already quantized model.

`--plan` creates no files. The compression ratio divides source tensor bytes by output tensor bytes, including scales and biases. The separate file byte counts include safetensors headers. `--verify` reopens the staged checkpoint, compares unchanged bytes, and measures RMSE, maximum absolute error and SNR for each converted tensor and globally. A noiseless result has a null dB value. Supported decoders must also load the tokenizer and produce logits. Check `decoder_verified` for unfamiliar architectures and evaluate task quality separately.

Publication requires a fresh directory. On macOS, `--force` swaps the completed export with the old directory and reports the retained backup in `previous_output`. Keep room for both versions.

### Calibrate MLX Q4

```sh
temper quantize ./model --calibrate prompts.jsonl --plan --json
temper quantize ./model --calibrate prompts.jsonl --auto-protect-budget 0.15 -o ./mixed --verify
```

Supply representative JSONL prompts, text or labeled examples. Calibration runs the dense, single-pass decoder and measures input-channel RMS over all positions. It requires a trace for every eligible projection. The JSON `calibration` list reports each matrix's relative activation-weighted squared error for Q4, Q8 and BF16, its selected bit width and the shared exponent.

`--awq` is on by default with calibration. It searches exponents from 0 to 1 in steps of 0.2 on up to 32 activation rows and 64 evenly spaced output rows per matrix. Siblings share one exponent. Temper multiplies the weight columns by the selected channel factors and divides the preceding RMSNorm gains by the same factors, accounting for centered norms. This leaves the floating-point function unchanged before storage rounding. Use `--no-awq` to measure promotions alone.

Every promotion competes on error reduction per additional byte, including scale and bias storage. The default allowance is 15% above the uniform Q4 tensor payload. Set `--auto-protect-budget 0` for folding alone. Explicit spectral selections take priority and consume the allowance first, even if they exceed it. Check `uniform_bytes`, `budget_bytes` and `quantized_bytes` in the plan. Evaluate quality on held-out prompts before deploying.

### Protect high-energy, high-rank attention layers

Spectral protection is off by default. Choose one selector to rank layers directly from their weights. The scan needs no prompts or calibration data.

```sh
temper quantize ./model --plan --protect-spectral-frac 0.33 --json
temper quantize ./model -o ./mixed --protect-spectral-top 2 --verify
temper quantize ./model -o ./mixed-bf16 --protect-spectral-frac 0.33 --protect-precision bf16 --verify
```

- `--protect-spectral-top K` selects exactly K eligible layers. K must be positive and no larger than the eligible count.
- `--protect-spectral-frac F` selects the ceiling of F times the eligible count, with 0 < F ≤ 1. For example, 0.33 selects two of six layers.
- `--protect-precision q8` (default) promotes the selected projections in an MLX Q4 export to affine Q8. The config records per-projection overrides. Use `bf16` to store the selected projections as BF16 with any base format. All other tensors follow the usual rules, including the floating-point fallback for unaligned rows. Promoting packed source weights cannot recover information lost in earlier quantization.

Temper reads `layer_types` from the text config and scores global attention only, skipping convolution and sliding-window blocks. Without layer types, it considers every decoder attention block with separate `q_proj`, `k_proj`, `v_proj` and `o_proj` matrices. Only these four projections receive protection.

Pool the singular values σ of the four matrices. Energy E = Σσ² measures weight magnitude. The participation ratio R = E² / Σσ⁴ measures the effective number of active directions. The score E × R favors layers that have both high energy and a broad spectrum. An all-zero layer gets zero rank and score. Temper computes the moments in FP64 from tiled Gram products. This score is a static heuristic. Evaluate the exported decoder on your workload.

`--plan` lists the layers by decreasing score, breaking ties by lower layer index. With `--json`, read `data.spectral.precision` and `data.spectral.layers`. Each entry includes `layer`, `energy`, `participation_ratio`, `score` and `selected`.

## Export and fuse

```sh
temper artifacts get tickets
temper artifacts export tickets --format mlx -o ./tickets-mlx
temper artifacts export tickets --format peft-dir -o ./tickets-peft
temper artifacts download tickets -o ./tickets.tar.gz
temper fuse tickets --plan
temper fuse tickets -o ./tickets-merged
temper infer ./tickets-merged "Please refund my duplicate charge." --json
```

The default directory export includes a manifest with SHA-256 digests and both LoRA layouts. `--format mlx` uses `adapters.safetensors` with transposed `lora_a` and `lora_b` tensors plus `adapter_config.json`. `--format peft-dir` pairs `adapter_model.safetensors` with the PEFT configuration under the standard filename. Use separate directories for the two layouts. Third-party loaders need matching architecture and module names. Shared-expert deltas and custom formats are most portable as fused checkpoints.

`temper fuse --model PATH --adapter-path DIR --save-path NEW_DIR` accepts external adapters. Fusion stages the output alongside its destination and publishes a new checkpoint after verifying the file layout. It does not overwrite the source or an existing destination. Allow space for rewritten shards. The result includes `temper_fusion.json` and retains the tokenizer and applicable model metadata.

Use `--plan --json` to see the selected precision, affected module names, projected storage and any warning before writing a checkpoint. Planning uses the adapter and model metadata without creating an output directory. `source_tensor_bytes` and `output_tensor_bytes` cover tensor payloads. Extra metadata, filesystem sharing and runtime scratch space are separate. `promotion_growth_bytes` shows how much the proposed conversion would add before applying the limit. `affine_sources` groups the source matrices by bit width, group size and scale dtype, including models that use multiple layouts.

- `--dtype auto` promotes adapted packed dense projections to FP16 when this adds at most 2 GiB across the whole checkpoint. Above that limit, Temper warns and keeps **all** projections in source precision. The limit is independent of the exporting Mac. Untouched tensors remain byte-identical and stacked routed experts keep the packed layout required for inference.
- `--dtype source` preserves the original representation. For ordinary MLX affine Q4 and Q8 projections with 32, 64 or 128 weights per group, Temper dequantizes the group, casts the scaled LoRA product to the scale dtype before addition, then asks MLX to compute new codes, scales and biases. It works in bounded row tiles. The original grouping stays fixed. Small deltas can still round away. A merge that leaves the entire checkpoint unchanged fails.
- `--dtype f16`, `bf16` and `f32` request a specific floating-point representation for supported tensors. Explicit conversions can exceed the limit and emit a warning when they do.
- Native Neutrino fusion refits the quantized representation, including row scales for fixed trellis codes. Requantized models can differ from live adapter inference. Compare the generated answer and logits on your task before deploying.

With an independent MLX-LM export, add `--verify-against /path/to/reference` to a fusion command. Temper reads both checkpoints, normalizes decoder prefixes and compares the sets of text tensor names, shapes, dtypes and every byte before it publishes the output. A mismatch fails and removes the staged directory. If tensor bytes differ, the error identifies the tensor and the zero-based byte offset within it. The check ignores vision tensors, tokenizer files and differences in shard layout. This option reads both complete language models, so it increases verification time.

[The hardware checks](validation.md) load fused checkpoints in Inferrax. To test your own export, run `inferrax generate /path/to/merged "Hello" 16` with an Inferrax build that supports the same base format.
