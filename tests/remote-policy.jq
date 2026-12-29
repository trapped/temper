def hashes: {sha256,mlx_sha256};
def metrics: map({step,tokens,policy_updates,kl_before_update,kl,grad_norm,reward,reward_std,rollout_sha256});
select(length == 11 and all(.[]; .ok))
| map(.data) as [$s,$i,$b,$r,$a,$w,$c,$q,$m,$n,$t]
| select(all([$s,$i,$b,$r][]; .status == "succeeded" and .device == "cpu"))
| select($i.reference_sha256 == $a.sha256 and $r.reference_sha256 == $a.sha256
    and $i.adapter_from == $s.id and $r.parent == $i.id and $b.reference_sha256 == "")
| select($i.config.policy.kl_ref == "initial" and $b.config.policy.kl_ref == "base"
    and $r.config.policy.kl_ref == "initial" and $i.config.policy.verifier == ["server"])
| select(($m|length) == 3 and ($n|length) == 3 and ($t|length) == 2)
| select($m[0].kl_before_update == 0 and $m[1].kl_before_update > 0 and $n[0].kl_before_update > 0
    and $m[0].reward == $n[0].reward and $m[0].reward_std == $n[0].reward_std)
| select($m[0].rollout_sha256 == $n[0].rollout_sha256)
| select(all(($m+$n+$t)[]; (.rollout_sha256|length)==.generations and .generations > 0
    and all(.rollout_sha256[]; test("^[a-f0-9]{64}$"))))
| select(($w|hashes) == ($q|hashes) and $w.sha256 != $c.sha256 and $w.sha256 != $a.sha256)
| select(($t|metrics) == ($m[1:]|metrics) and all($m[]; .policy_updates > 0 and .grad_norm > 0))
| {binary_sha256:$binary, model:$s.config.model,
   data:"Single prompt in a CPU loopback test. A server-owned verifier scores the first generated token ID divided by 256.",
   sft:($a|hashes),initial:($m|metrics),base:($n|metrics),resumed:($t|metrics),
   initial_artifact:($w|hashes),base_artifact:($c|hashes),resumed_artifact:($q|hashes)}
