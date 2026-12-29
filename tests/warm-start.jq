def metrics:
  map({step, reward, reward_std, kl_before_update, kl, policy_updates, grad_norm, tokens, generations, rollout_sha256});
def hashes: {sha256,mlx_sha256};
select(length == 11 and all(.[]; .ok))
| map(.data) as [$sft,$initial,$base,$resumed,$a,$i,$b,$r,$im,$bm,$rm]
| select(all([$sft,$initial,$base,$resumed][];
    .status == "succeeded" and .device == "metal" and .config.model == "qwen/qwen3.5-0.8b"))
| select($initial.config.policy.kl_ref == "initial" and $base.config.policy.kl_ref == "base"
    and $resumed.config.policy.kl_ref == "initial" and $initial.config.policy.kl > 0
    and $initial.reference_sha256 == $a.sha256 and $resumed.reference_sha256 == $a.sha256
    and $base.reference_sha256 == "" and $resumed.parent == $initial.id)
| select(($im|length) == 4 and ($bm|length) == 4 and ($rm|length) == 2)
| select($im[0].kl_before_update == 0 and $bm[0].kl_before_update > 0 and $im[0].reward == $bm[0].reward)
| select($im[0].rollout_sha256 == $bm[0].rollout_sha256)
| select(all(($im+$bm+$rm)[]; (.rollout_sha256|length)==4 and all(.rollout_sha256[]; test("^[a-f0-9]{64}$"))))
| select(all($im[]; .generations == 4 and .kl >= 0 and .kl_before_update >= 0))
| select(any($im[:2][]; .reward_std > 0 and .grad_norm > 0 and .policy_updates > 0))
| select(any($im[2:][]; .kl_before_update > 0 and .grad_norm > 0))
| select(($rm|metrics) == ($im[2:]|metrics) and ($r|hashes) == ($i|hashes)
    and $i.sha256 != $a.sha256 and $i.sha256 != $b.sha256)
| {platform:$platform,binary_sha256:$binary,model:$sft.config.model,checkpoint:"Qwen3.5-0.8B-4bit",
   data:"examples/rlvr.jsonl, same two arithmetic rows for SFT and RLVR. Checks policy math and checkpoint recovery.",
   policy:($initial.config.policy | .verifier = ["temper","verify"]),learning_rate:$initial.config.learning_rate,
   initial_reference_sha256:$initial.reference_sha256,sft:($a|hashes),
   initial: {metrics:($im|metrics),artifact:($i|hashes)},base: {metrics:($bm|metrics),artifact:($b|hashes)},
   resume_from_step_2: {metrics:($rm|metrics),artifact:($r|hashes)}}
