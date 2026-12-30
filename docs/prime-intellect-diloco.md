# DiLoCo and TOPLOC on one host

The [DiLoCo module](../src/dist/diloco.blood) and [activation verifier](../src/dist/toploc.blood) are native Blood APIs. The tests serialize each update, exercise the receiver and check every replica in one CPU process. For separate processes, use [DiLoCo over TCP](../src/dist/diloco.md) to synchronize after local steps or [synchronous workers](distributed.md) for per-step reduction.

## Reproduce the measurements

Build the executable first. The `diloco` filter also runs the loopback tests, which launch `.build/temper` as separate processes.

```sh
make build
TEMPER_WAVE7_BENCH=1 BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 \
  blood --db .blood/build --frozen test --release --engine native --show-output -k diloco
blood --db .blood/build --frozen test --release --engine native --show-output -k toploc
```

### What went over the wire

The [in-process benchmark](../src/dist/diloco_tests.blood) trains a 64 × 64 next-token table on four transition distributions. The islands start together and perform 32 local SGD steps per round for 16 rounds. Evaluation uses the same mixture for all methods. The control explicitly averages all four gradients at each step. The outer optimizer uses rate 0.6 and momentum 0.4. Initial NLL was 4.147474326 nats.

| Method | Bytes across all directions | Final NLL |
| --- | ---: | ---: |
| Per-step FP32 ring AllReduce, payload lower bound | 50,331,648 | 0.731037600 |
| FP32 DiLoCo, serialized | 2,127,840 | 0.731081592 |
| INT8 DiLoCo, serialized | **563,168** | **0.731081908** |

The 64 INT8 uploads totaled 281,680 bytes. The 64 deliveries of the merged update added 281,488 bytes. These counts include the 116-byte [transport header](../src/dist/protocol.blood), metadata, signed codes and FP32 block scales. The FP32 ring comparison counts only `2 × (4 − 1) × 4,096 × 4 × 512` tensor bytes across all links. It conservatively charges the ring zero framing overhead.

- **89.37× less traffic** against the ring payload, with an absolute NLL difference of 0.0000443075.
- **3.78× smaller serialized frames in aggregate** against FP32 DiLoCo. Per tensor, 4,096 codes and 16 scales take 4,160 bytes versus 16,384 FP32 bytes. Exactly 4× applies only to the values before scales and headers.
- **Scope.** These are logical application bytes. Initial distribution, handshakes, retransmission, IP framing and a new learner's bootstrap are outside the benchmark. The experiment measures neither WAN throughput nor time to train a large decoder.

A separate decoupled run rotated one stalled island out of each round. The syncer received three uploads per round and sent each result to all four islands. It delivered 0.731046337 NLL with 211,260 upload bytes and 281,488 broadcast bytes. This run used 25% fewer local updates. The loss is evidence for this synthetic task only.

## Synchronize a fragment

[DiLoCo](https://arxiv.org/abs/2311.08105) separates frequent local optimization from a slower outer optimizer. [Prime Intellect's OpenDiLoCo](https://www.primeintellect.ai/blog/opendiloco) and [INTELLECT-1](https://www.primeintellect.ai/blog/intellect-1) motivate compressing the infrequent pseudo-gradients. The [decoupled variant from Google DeepMind](https://deepmind.google/blog/decoupled-diloco/) motivates a separate syncer and independent fragment progress.

1. Initialize `di_init(config, weights)` and one `di_island` per replica. Assign each disjoint fragment its own `fragment` ID, state and clock. The anchor includes the fragment configuration, outer version, global weights and velocity.
2. Run `di_sgd` locally or call `di_inner` with the weights produced by an external inner optimizer and the token count. Keep any local optimizer state at the learner. With full quorum, exactly `inner_steps` updates are required.
3. Start `di_begin` with a monotonically increasing attempt timestamp and a 32-byte group session key. Each selected island sends `di_upload` with that attempt ID. The syncer calls `di_offer` with the authenticated sender identity and its own arrival time. Arrange key distribution and transport authentication outside this reference. A group key alone cannot distinguish group members.
4. Poll `di_ready`. When ready, `di_commit` returns the accepted IDs and one encoded broadcast. Apply it with `di_follow` on every replica. Both sides integrate the decoded mean. An island that missed a version needs all missing broadcasts in order or a fresh trusted snapshot.

**Update rule.** Upload `Δᵢ = global − localᵢ` using the [block codec](../src/train/quant_opt.blood) with 64 or 256 values per absmax. A block size of zero selects the FP32 control. The syncer combines reports in island-ID order with FP64 sums. It compresses the mean again for transmission. Given the decoded update `g`, Nesterov computes `v ← μv + g` and `global ← global − η(g + μv)`. The test checks these against two hand-computed updates.

**Decoupled lane.** With quorum below the island count, a learner can take more than the minimum local interval. The syncer weights each snapshot by `tokens² / steps`. The first quorum starts a half-open grace period capped by the original deadline. All islands arriving early ends the wait immediately. A timeout without quorum leaves the model unchanged. A retry uses a fresh attempt ID. A broadcast supersedes any speculative local work since capture. The caller schedules fragment offsets and chooses the grace budget. The [TCP implementation](../src/dist/diloco.md#restart) persists fragment updates for catch-up and restart.

In the simulated clock test the second report arrived at 103 ns. A third at 112 ns joined the update. A fourth at the 113 ns cutoff missed it. The next quorum published at its hard deadline without that island. Replaying both updates restored the stalled island exactly. Tests also cover replay, duplicate sender, cross-fragment substitution, bad authentication, checksum failure and truncation.

## Check rollout activations

[TOPLOC](https://arxiv.org/abs/2501.16007) compares salient activations under small numerical differences. Temper's variant uses this workflow.

1. Independently choose the trusted model fingerprint, layer, token history, first scored row, width and `k`. Build `toploc_trace`. Use a fingerprint covering the exact effective weights, including adapters.
2. At generation, call `toploc_digest` on the contiguous, time-major hidden rows. The digest selects the `k` largest magnitudes with stable index ties. It folds their indices injectively and stores a polynomial mapping those positions to signed BF16 words.
3. Recompute the same rows, for example in one prefill. Call `toploc_verify` with the expected trace and the saved record. Inspect `accepted` and `reason`. Invalid numeric inputs fail the call. A damaged record, wrong model, different transcript, or excessive activation differences each have a distinct diagnostic.

The CPU thresholds allow at most `floor(k/32)` exponent or support mismatches, mean BF16 mantissa distance 1.5 and median 1. A one-step rounding change may cross an exponent boundary. Relative norm change and normalized eight-bucket signed sketch distance must each be at most 0.01. These are local test thresholds. Establish acceptance and rejection rates per model and backend before relying on them.

For 32 × 4,096 FP32 activations the input was 524,288 bytes. At `k = 128` the record used 408 bytes, including 120 header bytes, 256 coefficient bytes and a 32-byte checksum. Exact and perturbed inputs passed. Changing only the below-cutoff values triggered the sketch check. In a separate tiny two-layer decoder test, one prefill verified 32 greedy incremental steps. Replaying with independently initialized weights failed even under the original model label.

**Trust boundary.** The digest is an approximate consistency check. It can miss changes, and anyone able to replace a record can recompute its unkeyed checksum. Authenticate the record separately and recompute from trusted weights and tokens. It does not prove execution, answer correctness or reward validity.
