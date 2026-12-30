# DiLoCo over TCP

`temper worker diloco NODE.json` runs a CPU coordinator or one CPU training island. Each process loads the same frozen decoder. Islands perform local SGD on private SFT shards, then send one compressed pseudo-gradient and one TOPLOC activation digest per outer step. The coordinator verifies the digest, applies a Nesterov update and serves the compressed broadcast to each island.

## Try three islands locally

Run from the checkout with Bash, `jq` and OpenSSL. This example starts a fresh job, uses port 18788 on loopback and keeps temporary files under `.build`. The built-in tiny decoder is for testing.

```bash
make build
umask 077
d=$(mktemp -d .build/diloco.XXXXXXXX)
cat > "$d/coordinator.json" <<JSON
{
  "state": "$d/leader",
  "job": {
    "name": "support", "rounds": 3, "probe": [256,97,98,99,100],
    "lane": {
      "fragment": 7, "islands": 3, "quorum": 2, "inner_steps": 64,
      "block": 256, "grace_ns": 1000000000, "timeout_ns": 60000000000
    }
  }
}
JSON
for i in 0 1 2; do
  awk -v id="$i" '(NR-1)%3 == id' examples/support.jsonl > "$d/$i.jsonl"
  jq --argjson id "$i" --arg d "$d" '
    .island = $id | .coordinator = "127.0.0.1:18788" |
    .state = "\($d)/island-\($id)" | .data = "\($d)/\($id).jsonl"
  ' "$d/coordinator.json" > "$d/$i.json"
done

k0=$(openssl rand -hex 32)
k1=$(openssl rand -hex 32)
k2=$(openssl rand -hex 32)
temper_fragment() {
  .build/temper worker diloco "$d/$1.json" --model test/tiny-qwen3 --json
}
TEMPER_CLUSTER_TOKEN="$k0,$k1,$k2" temper_fragment coordinator &
leader=$!
TEMPER_CLUSTER_TOKEN="$k0" temper_fragment 0 &
a=$!
TEMPER_CLUSTER_TOKEN="$k1" temper_fragment 1 &
b=$!
TEMPER_CLUSTER_TOKEN="$k2" temper_fragment 2 &
c=$!
wait "$a" && wait "$b" && wait "$c" && wait "$leader"
jq '{anchor, progress, proofs, completed, socket}' "$d/leader/result.json"
```

The coordinator writes the final adapter to `$d/leader/adapter-3/`. Check that the four `result.json` files report the same `anchor` and journal `head`. The coordinator's `progress` counts local steps included per island. With three full quorums the counts are `[192,192,192]`.

## Across machines

- Copy the same `job` object and pin the same model, tokenizer and Temper build. Choose valid probe token IDs for the model. On the coordinator omit `island`, `coordinator` and `data`. On each island set a distinct zero-based `island`, a local JSONL `data` path and a numeric `coordinator` endpoint. Give every process a private state directory. Use explicit `state` and `data` paths without `..` components. Relative paths start at the process working directory.
- Provision a separate random 32-byte lowercase hex credential for each island. Set `TEMPER_CLUSTER_TOKEN` in the coordinator environment to the comma-separated list in island order. Give each island only its own credential. Keep the keys in a private secret store for restarts. Keep shell tracing off.
- The listener defaults to `127.0.0.1:18788`. Forward it from each island with `ssh -N -L 127.0.0.1:18788:127.0.0.1:18788 COORDINATOR` and use `127.0.0.1:18788` in the island JSON. A different local tunnel port works too. With `--json` the coordinator prints its bound address in a startup record on stderr and one final result or error on stdout. `--quiet` hides the startup record unless `--port 0` asks the coordinator to pick a free port. `TEMPER_WORKER_HOST` selects a numeric bind IP. HMAC authenticates traffic but leaves the update bytes visible, so use encrypted tunnels between hosts.
- Run `temper worker diloco NODE.json --model CHECKPOINT --json` on each host. Set `timeout_ns` long enough for startup, all inner steps, verification and retries. The first quorum starts a grace interval capped by the round deadline. Full participation commits immediately. A round that misses quorum stops with its accepted work on disk.

### Fragment and proof

Each job synchronizes one selected decoder fragment. `layers` (default 2) selects the top layers and `targets` (default `all`) selects projections. Give disjoint fragments different job names, `lane.fragment` IDs, ports and directories. Start a separate job for each fragment. The default uses LoRA rank 8 and alpha 16. Rank zero uses dense deltas. The local learning rate defaults to 0.01. Shards are bounded to 64 MiB and 16,777,216 encoded tokens. Overlength rows fail instead of truncating.

`lane.block` selects 256 or 64 signed INT8 codes per FP32 scale, or 0 for FP32. Every upload carries the model, fragment, step and island context through the authenticated metadata. The receiver reconstructs the candidate from the decoded delta, reruns the pinned token probe and checks its hidden activations against the [TOPLOC digest](toploc.blood). The digest checks consistency on that probe. It cannot certify the island's training history or the quality of its data.

The [reducer](diloco.blood) combines accepted deltas in island order. Full-quorum lanes use equal weights. Partial-quorum lanes use `tokens² / steps`. Both sides apply the same decoded mean with `lane.rate` (0.7) and `lane.momentum` (0.9). Local shards stay on their respective machines.

### Restart

Rerun the same command with the original keys, data, job, model and state directory. Each connection uses a fresh challenge and HMAC-SHA256 session key. Both sides persist per-island nonce counters. Requests with unknown identities, old counters, wrong anchors or bad step tags cannot claim a slot.

The signed SHA-256 manifest selects one of two tensor slots containing weights, momentum and any partial inner step state. Each accepted upload is saved before its acknowledgement. The coordinator seals `update-N.bin` before publishing version `N+1`. If interrupted between writes, it rechecks the saved proofs and independently reconstructs the sealed update. A reconnecting island consumes missed versions in order. Only included contributions advance its data cursor, so excluded examples can be retrained from the new base.

Retain the complete journal and counters. Journal storage grows by one compressed broadcast plus receipts per round. After the last step the coordinator waits up to one more timeout for late islands. Restart the coordinator on its existing directory to serve late catch-up. Use a fresh directory for a new job. Protect these files against rollback or deletion.

## Measured failure recovery

```sh
make build
BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_COHORT=0 \
  blood --db .blood/build --frozen test --release --engine native \
  --show-output -k "diloco transport loopback"
```

The [loopback test](di_live_tests.blood) kills one of three workers after its first acknowledged contribution, waits for the healthy pair to finish the next round and restarts the killed worker. With 12,288 trainable parameters and 64 inner steps, the accepted groups were 3, 2 and 3. All eight contributions, nine deliveries, weights, momentum and cursors matched an independently repeated training run.

| Local M1 release run | Bytes | Relative to measured TCP |
| --- | ---: | ---: |
| Coordinator received | 128,423 | |
| Coordinator sent | 138,388 | |
| **TCP payload, both directions** | **266,811** | **1×** |
| Analytical FP32 ring, same 3/2/3 participation | 31,457,280 | 117.90× |
| Analytical FP32 ring, all three every step | 37,748,736 | 141.48× |

Counters sum successful socket reads and writes at one endpoint. This run used 55 connections, including handshakes, headers, polling, proofs and catch-up. Poll counts vary. The comparison sums `2 × (participants − 1) × 4 × 12,288 × 64` per round for the ring's tensor payload. It excludes ring framing. These measurements cover loopback application bytes only. IP/TCP headers, retransmissions, tunnel overhead, model distribution and cross-host WAN performance are outside the measurement.
