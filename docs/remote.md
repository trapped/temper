# Run training on a second Mac

Run the same executable on both machines. The client transfers the selected training and evaluation data. The server uses weights registered in its own workspace, starts a detached worker, keeps checkpoints and returns live run snapshots and artifacts. No external control plane or account is involved.

## Prepare the worker

If the host already has Temper, use that binary. Otherwise build the relocatable Apple Silicon bundle and copy the whole folder to a private directory on the worker. Use your own SSH alias in place of `training-mac`. The destination below assumes a fresh install.

```sh
make bundle
ssh training-mac sw_vers -productVersion
ssh training-mac 'mkdir -m 700 "$HOME/temper-worker"'
scp -r .build/temper-macos-arm64 training-mac:temper-worker/
ssh training-mac 'cd temper-worker/temper-macos-arm64 && shasum -a 256 -c SHA256SUMS'
```

The bundle includes the program, rewritten library paths, local ad-hoc signatures, MLX libraries, the MLX Metal library and license notices. Keep `lib/` and `licenses/` beside the binary. The [compiled component notices](MLX-THIRD-PARTY-NOTICES.md) cover the tested Homebrew build. Review the licenses again if you change the binaries or their dependencies. The worker needs compatible macOS and the model files. The Blood compiler and Homebrew are only needed on the build machine.

Check the version printed by `sw_vers` against each deployment target in the bundle’s `requirements.txt`. For example, the tested bundle targets macOS 15.0 for the executable and 27.0 for the Homebrew MLX libraries. Both test machines ran 27.2.1. For an older worker, build with compatible libraries. The checksums cover the signed binary, shared libraries, Metal library, deployment targets and notices.

Read [Security and privacy](../SECURITY.md) first. Use a single-user development host and keep the worker directory private. Open a terminal on the worker and keep the server running there.

```sh
cd "$HOME/temper-worker"
export TEMPER_HOME="$PWD/state"
g="$PWD/temper-macos-arm64/temper"
"$g" doctor
"$g" models add Muse-Glimmer-1.5-30B \
  "$HOME/models/Muse-Glimmer-1.5-30B-MLX-4bit"
"$g" server --port 18787 --verifier "$g" --verifier-args '["verify"]'
```

Omit the verifier flags for supervised-only operation. To use a custom checker, the **operator** sets the executable and fixed arguments, for example `--verifier /usr/bin/python3 --verifier-args '["/absolute/path/check.py"]'`. The [stdin and stdout contract](training.md#grpo-with-deterministic-verification) is the same locally and remotely. Remote clients can select only `server`. A policy job can resume only while the same operator command is configured.

## Connect from the client

In a second terminal open an SSH forward from the client. The training server listens on the worker's loopback interface. An SSH connection supplies authentication and transport protection. There is no application password or TLS in the worker itself. Keep this port private and use a dedicated workspace. Anyone with access to the local listener can inspect its runs, fetch artifacts or submit work.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18788:127.0.0.1:18787 training-mac
```

In the client repository, submit a two-layer training job.

```sh
u=http://127.0.0.1:18788
temper models list --remote "$u"
temper train examples/reasoning.jsonl --remote "$u" --name remote-muse \
  --model Muse-Glimmer-1.5-30B --device metal --rank 8 --lora-scale 2 \
  --num-layers 2 --mask-prompt --current-date 2026-02-28 \
  --learning-rate 0.00005 --epochs 4 --detach
temper runs watch remote-muse --remote "$u"
temper runs metrics remote-muse --remote "$u" --json
temper artifacts export remote-muse --remote "$u" --format mlx -o ./remote-adapter
```

Plain HTTP is limited to loopback. `localhost` is sent to `127.0.0.1`. The client also accepts an explicit trusted HTTPS endpoint. The built-in server only speaks HTTP on loopback. Prefer the SSH forward above. Credentials, query strings and fragments are rejected in server URLs. `--compute remote` reads `TEMPER_REMOTE` when no `--remote` was supplied.

A plan or preflight with `--remote` sends the dataset too. Resolve client-side files locally and use a model ID in the request. Override a local YAML recipe with `--model Muse-Glimmer-1.5-30B --adapter-path none`. Initialize from a previous server run with `--adapter-from RUN`. For GRPO and RLVR, the worker [freezes the initial policy](training.md#warm-starting-rlvr-from-sft) for KL by default. To select the unadapted model, pass `--kl-ref base`. Export remotely trained adapters with `artifacts export` once the run finishes. Use the same base checkpoint for local inference or fusion. The client verifies downloaded safetensors against the manifest.

The CLI cannot read a remote Mac’s UMA or tokenizer. It marks the memory budget as unknown, uses conservative defaults and reserves the full 8,192-token ceiling when `--max-length` is omitted for a pretrained model. Before training, the worker then runs preflight against its own tokenizer. For hardware-specific tuning, generate `--plan --yaml` on the worker or specify the key overrides in your recipe.

`make verify-remote-policy` exercises SFT, both KL reference choices, resume and MLX export on a loopback server. This CPU test needs `jq` and uses the bundled test model in separate temporary client and server directories.

You can detach from the TUI and reconnect. `temper runs cancel RUN --remote "$u"` requests a cooperative stop. `temper runs resume RUN --epochs 6 --remote "$u"` creates a child run from the latest saved checkpoint. A lock serializes worker training within one server workspace. Stopping the HTTP server leaves detached jobs running. To reconnect, start the same server with the same `TEMPER_HOME`. Jobs, data and checkpoints are durable files on that host.

Downloads from the API and dashboard use the catalog repository ID in `adapter_config.json`. If you trained from a custom or quantized checkpoint, keep track of the exact base revision yourself and select that base when reloading or merging. The local adapter keeps its original path. HTTP responses omit the worker’s local checkpoint path and verifier arguments. Datasets appear by filename. Run names, metrics, generated evaluation text and adapter weights can still be sensitive.

## Training HTTP API

Use `Content-Type: application/json` on POST requests. The server accepts loopback Host values only and refuses requests with `Origin` or `Sec-Fetch-Site` headers. These checks do not verify client identity. The request size limit is 64 MiB after JSON encoding. The CLI wraps its own `--json` output in `{"ok":true,"data":...}`. The server returns the underlying value directly.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Service and version |
| GET | `/v1/models` | Catalog with availability on the worker |
| GET, POST | `/v1/projects` | List or create projects |
| POST | `/v1/runs/plan` | Validate a submission, optionally with preflight |
| GET, POST | `/v1/runs` | List or submit runs |
| GET | `/v1/runs/{id}` | Inspect run state |
| GET | `/v1/runs/{id}/snapshot` | State, events, metrics and checkpoints for one poll |
| GET | `/v1/runs/{id}/metrics`, `/events` or `/checkpoints` under the same run | Inspect one timeline |
| POST | `/v1/runs/{id}/cancel`, `/resume` or `/project` under the same run | Request cancellation, resume or change project |
| GET | `/v1/runs/{id}/artifact` | Inspect promoted step, sizes and checksums |
| GET | `/v1/runs/{id}/artifact/{file}` | Download an artifact component or `archive` |

A minimal self-contained preflight against the built-in decoder works without downloading weights.

```sh
curl -fsS "$u/v1/runs/plan" -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "config": {"model":"test/tiny-qwen3","dataset":"demo.jsonl","device":"cpu"},
  "raw": "{\"prompt\":\"2+2?\",\"completion\":\"4\"}\n",
  "preflight": true
}
JSON
```

The server takes `raw` and optional `validation` as JSONL strings. The dataset name is a label. For the schema see [Submission](../src/client/api.blood), [Config](../src/train/plan.blood) and [the route handlers](../src/service/training.blood). The inference API is a separate [local listener](usage.md#serve-a-model).
