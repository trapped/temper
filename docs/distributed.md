# Distributed training

One `temper train` process coordinates a set of `temper worker` processes. Every participant needs the same Temper build, base checkpoint and tokenizer. Only the coordinator needs the dataset, initial adapter and run directory. Each worker holds the whole base model. The fleet splits work across Macs, so each Mac still needs enough memory for its own copy.

For independent local training intervals and compressed outer updates, use [`temper worker diloco NODE.json`](../src/dist/diloco.md). The commands below use the synchronous protocol.

## Try two workers

Use a password manager to generate one random, high-entropy secret for the cluster. In **each** worker and coordinator terminal, run these lines and paste the same secret at the hidden prompt. Keep it out of shell history, YAML, command arguments and logs.

```sh
read -rs TEMPER_CLUSTER_TOKEN && export TEMPER_CLUSTER_TOKEN
```

Start one worker per terminal. The [example](../examples/distributed.yaml) uses the built-in tiny model and CPU so you can test everything on a single Mac.

```sh
temper worker --port 18801
```

```sh
temper worker --port 18802
```

In the coordinator terminal, run from the repository root.

```sh
temper train -f examples/distributed.yaml --preflight
temper train -f examples/distributed.yaml
```

`--plan` previews the worker list offline. `--preflight` also checks the data, authenticates the workers and compares base fingerprints. Stop the workers with Ctrl-C and `unset TEMPER_CLUSTER_TOKEN` when finished.

## Move the first worker to a second Mac

Start `temper worker --port 18788` on the second Mac with the same secret. On the coordinator Mac, leave the second worker on port 18802 and replace the first local worker with this tunnel. Substitute your SSH destination and keep the tunnel open.

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18801:127.0.0.1:18788 user@worker.example
```

Run the same example again. For a real checkpoint, pass `--model` on each worker and the coordinator. Paths can differ. Set `--device` independently for each process. Use `--peers` to override YAML, including when resuming.

```sh
peers='127.0.0.1:18801@3,127.0.0.1:18802@1'
temper train examples/support.jsonl --model test/tiny-qwen3 --device cpu \
  --batch-size 4 --peers "$peers"
temper train --resume RUN_ID --iters 12 --peers "$peers"
```

Weights are positive integers and default to one. The example assigns three of four rows to the first worker. Temper distributes whole rows across one accumulated update, including short final batches. Weights control workload only. SFT, CPT, decision, DPO and SimPO use the single-node example weights and global microbatch denominators. Each worker returns FP32 gradient sums. The coordinator reduces in peer order, clips and applies AdamW once, then broadcasts the updated parameters. FP32 summation order can change low bits.

## RLVR and GRPO

```sh
temper train -f examples/rlvr.yaml --model test/tiny-qwen3 --device cpu \
  --group-size 4 --max-new-tokens 16 --peers "$peers"
```

Workers split seeded draws, even within a prompt group. The coordinator restores prompt and draw order, checks token IDs and verifier request hashes, rechecks rewards and computes advantages over **whole** groups before the central policy update. Distributed jobs default to the built-in exact-answer verifier. For a custom deterministic checker, configure the same behavior on every worker and the coordinator with `--verifier` and `--verifier-args`. The wire protocol never supplies executable paths. Verifiers must be safe to repeat.

## Transport and recovery

- Workers bind to `127.0.0.1` by default. `TEMPER_WORKER_HOST` accepts a numeric bind address. Use trusted workers and encrypted tunnels between hosts. The protocol authenticates traffic without encrypting training data.
- Protocol `TMPD0001` uses fresh nonces, HMAC-SHA-256 and SHA-256 digests for both metadata and tensor data. Each frame allows 16 MiB of JSON and 256 MiB of FP32 tensors. Use up to 32 distinct peers.
- A lost connection, I/O timeout or restarted worker triggers one replay of the last acknowledged parameters and the same round. Authentication and integrity errors fail closed. Set `TEMPER_CLUSTER_TIMEOUT` in seconds on each Mac for longer rounds (default 300).
- A step advances only after every worker acknowledges the parameter digest. Check `shards.jsonl` in the run directory for assignments and input/output hashes. On persistent failure, restart workers and resume from a saved checkpoint with `--peers`. Use `--save-every 1` when every completed step must be recoverable.
