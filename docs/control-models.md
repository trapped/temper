# Continuous control

The [Blood policy](../src/train/control_policy.blood) takes one numeric snapshot per tick and returns a factored action distribution and a scalar value. Its design draws on [Chi McIsaac's Inkling experiment](https://chimcisaac.co/writing/inkling). This is a small trainable CPU model with its own parameters. It has no dependency on a language model, text interface or game.

## Try a closed loop

```sh
BLOOD_NO_VERDICT_CACHE=1 blood --db .blood/build --frozen test \
  --release --engine native --show-output -k "nontext control"
```

[The YAML fixture](../examples/control-dagger.yaml) drives the native DAgger example test. Three switches regulate three continuous residuals. Every tick the simulator applies `x' = 0.85x − u + noise` on each axis, where `u` is −0.35 or +0.35. The teacher chooses the sign that minimizes the next squared error before disturbance. The **student** chooses the action actually applied.

The test runs ten 18-tick training episodes. Each episode adds labels to a bounded replay set and ends with eight full-set updates. Six additional disturbance seeds are reserved for evaluation. This fixture is independent of `temper train`.

## Integrate a sensor stream

1. Set `ControlShape` with the sensor count, intermediate MLP size, backbone width, action cardinalities, attention window and convolution width. Initialize with `control_init(shape, seed)` and allocate `control_ring(model)` once per live environment.
2. Call `control_tick(model, mut ring, snapshot)`. Read `ring.action` for a greedy action or call `control_sample(model.shape, mut ring, mut rng)` to draw factors and obtain the joint behavior log probability. Read `ring.value` for the critic. Both `probabilities` and `logp` store consecutive factor slices.
3. Call `control_reset(mut ring)` at each episode boundary and when changing models. Updating the policy increments its revision. An old live ring rejects updated weights until reset. To preserve context across an update, replay the last window of raw snapshots after resetting.
4. Save raw history through the decision tick for training. A `ControlExample` accepts a nonempty chronological prefix up to the configured window. The training replay differentiates every retained observation through the shared encoder.

Two affine layers with tanh map the snapshot to one vector. Attention stores only the most recent `W` keys and values. A parallel depthwise temporal convolution stores `K ≤ W` encoded vectors. The persistent history occupies `8d(2W + K)` bytes for FP64 width `d`, plus fixed scratch. Keys and values depend on their own tick only. This prevents evicted history from surviving indirectly through convolution. Training and dataset aggregation allocate their own storage outside the inference loop.

## Train or sample opponents

- **[PPO](https://arxiv.org/abs/1707.06347)** uses a `ControlReturn` with the behavior log probability, advantage and return supplied by the collector. The ratio uses the sum of factor log probabilities. Clipping applies once per joint action. Value regression and an entropy bonus remain active when the actor clips. `control_loss` exposes the averaged analytical gradient. `control_update` checks the entire minibatch before applying SGD.
- **[DAgger](https://proceedings.mlr.press/v15/ross11a.html)** uses `dagger_init` and `dagger_tick`. Supply a function from the current snapshot to one teacher action per factor. Pass `data.student.action` to the environment. `dagger_update` fits the teacher by joint negative log likelihood over the accumulated raw windows and resets the live ring. A full buffer replaces the oldest example. Reset the student's ring between episodes even when skipping an update.
- **[Prioritized fictitious self-play](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf#page=3)** selects snapshot IDs. The caller owns those snapshots and runs matches. Use `pfsp_record` with learner scores 0, 0.5 or 1. `pfsp_sample` weights squared learner loss rates with 5% uniform exploration, excludes the live policy and assigns a 50% initial win rate to unseen opponents. An unbeaten pool falls back to uniform sampling.

## M1 CPU validation

| Test | Result |
| --- | --- |
| PPO finite differences | 112/112 coordinates passed both 1% gates. Worst first pair 7.33e−8, worst fitted slope 2.64e−8. |
| KV and short filter | 586 ticks across windows 1, 5, 13 and 256 matched fresh replay exactly. The Blood allocation counter recorded zero tick allocations and 8,790 for the independent replays. |
| DAgger, 180 labels and 80 updates | Held-out joint NLL 3.086477 → 0.813687. Exact actions on the same initial-policy histories rose from 0/96 to 66/96. |
| Fresh student trajectories on held-out seeds | 78/96 joint actions agreed with the teacher. Mean squared residual fell from 2.030304 to 0.095904. |
| PFSP, 4,096 seeded draws | 2,655 difficult, 691 tied, 62 unbeaten, 688 unseen, zero self. Replaying the seed reproduced the sample order. |

## Delayed sensors and unseen dynamics

`control_loop(model, delay)` allocates `delay × sensors` FP64 readings up front. `control_observe` uses snapshot `max(0, t − delay)`, repeating the initial reading during startup. The policy never sees future observations. Call `control_episode_reset` between episodes and after updating the policy. Across 320 ticks, including episodes shorter than the delay, logits, probabilities and values matched an independent chronological replay exactly.

The same frozen DAgger policy drove three signed actuators. Each tick updates the velocity residual by adding `(disturbance − damping × residual − action) / inertia`. Actions have magnitude 0.35. Disturbance is uniform on the symmetric interval with the listed half-range. Training used only the nominal plant. All evaluation seeds were held out.

| Plant | Inertia | Damping | Disturbance | MSE at 0 ticks | 1 tick | 2 ticks | 4 ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 1.0 | 0.15 | 0.45 | 0.1125 | 0.2481 | 0.4401 | 0.8498 |
| Lighter | 0.8 | 0.24 | 0.60 | 0.2534 | 0.4520 | 0.6615 | 0.9838 |
| Heavier | 1.6 | 0.07 | 0.72 | 0.1005 | 0.2073 | 0.3393 | 0.6580 |

`control_timed` measures queue handling through greedy action selection. The timer excludes simulation and percentile sorting. Each cell covers 16 episodes of 256 ticks. The M1 release run recorded **zero hot-path heap allocations** across all 49,152 trained-policy ticks. The nominal plant had these nearest-rank latencies.

| Sensor delay | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: |
| 0 | 1,084 ns | 1,208 ns | 1,250 ns |
| 1 | 1,083 ns | 1,125 ns | 1,208 ns |
| 2 | 1,083 ns | 1,166 ns | 1,208 ns |
| 4 | 1,083 ns | 1,167 ns | 1,250 ns |

To reproduce, run `BLOOD_NO_VERDICT_CACHE=1 blood --db .blood/build --frozen test --release -k "nontext control" --engine native --show-output`. These measurements cover a synthetic controller with width 10 and a five-tick window. Scheduling and timer overhead affect latency. A short compute time does not recover the tracking accuracy lost to delayed observations.
