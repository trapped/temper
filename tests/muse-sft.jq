# Both recipes use the public reasoning example, including the validation split.
def close($x): (. - $x | fabs) < 1e-10;
def record_stats($n; $labels):
  .records == 1 and .prefix_checks == 1 and .total_tokens == $n
  and .min_tokens == $n and .max_tokens == $n and .supervised == $labels;
select(length == 5 and all(.[]; .ok))
| map(.data) as [$p,$r,$m,$cp,$a]
| (if $long then {n:1536, labels:202, group:1, updates:1, evals:[1]}
   else {n:175, labels:15, group:4, updates:8, evals:[4,8]} end) as $case
| select($p.weights_available and $p.trainable == 32243712 and $p.config == $r.config
    and ($p.preflight.train | record_stats($case.n; $case.labels))
    and ($p.preflight.validation | record_stats($case.n; $case.labels)))
| select($r.status == "succeeded" and $r.device == "metal" and $r.step == $case.updates
    and $r.microbatch == $case.updates*$case.group and $r.tokens == $r.microbatch*$case.labels)
| select($r.config | .model == "meta-models/muse-glimmer-1.5-30b" and .recipe == "sft"
    and .rank == 16 and .num_layers == 16 and .alpha == 320 and .dropout == 0.05
    and .mask_prompt and .grad_checkpoint and .batch_size == 1 and .accumulation == $case.group
    and .warmup_steps == 12 and .schedule_steps == 120 and .schedule == "cosine")
| select(($m|map(.step)) == [range(1;$case.updates+1)]
    and all($m[]; .step == .optimizer_step and .microbatch == .step*$case.group
      and .tokens == .microbatch*$case.labels and .loss > 0 and .grad_norm > 0
      and (.step as $i | .lr | close(1e-6+($i-1)*19e-6/12))
      and .step_ms > 0 and .metal_gpu_ms > 0 and .metal_submissions > 0
      and .metal_dispatches > .metal_submissions and .metal_overflow == 0
      and .metal_upload > 0 and .metal_readback > 0))
| select(($m|map(select(.eval_loss >= 0)|.step)) == $case.evals
    and all($m[] | select(.eval_loss >= 0); .eval_tokens == $case.labels)
    and $r.eval_loss == $m[-1].eval_loss and $r.eval_loss > 0 and $r.eval_loss < $m[0].loss)
| select(($cp|map(.step)) == $case.evals
    and all($cp[]; .optimizer_step == .step and .microbatch == .step*$case.group and .pending == 0)
    and $a.step == $r.best_step and $a.step == ($m|map(select(.eval_loss >= 0))|min_by(.eval_loss)|.step)
    and $a.mlx_bytes > 0 and ($a.mlx_sha256|test("^[a-f0-9]{64}$")))
| select(if $long then $m[0] | .metal_peak_checkpoints > 0 and .metal_submissions <= 49
      and .metal_upload < 250000000 and .metal_readback < 250000000
    else $m[-1].loss < $m[0].loss end)
| {platform:$platform,binary_sha256:$binary,wall_ms:$elapsed,
   tokens_per_sample:$case.n,supervised_per_sample:$case.labels,trainable:$p.trainable,
   updates:$r.step,microbatches:$r.microbatch,eval_steps:$case.evals,promoted:$a.step,
   metrics:($m|map({step,lr,loss,eval_loss,step_ms,metal_gpu_ms,metal_submissions,metal_upload,
                    metal_readback,metal_peak_scratch,metal_peak_checkpoints}))}
