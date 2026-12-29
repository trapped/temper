def hashes: {sha256,mlx_sha256};
def training: .config | {model,rank,num_layers,alpha,dropout,recipe,learning_rate,seed,thinking,current_date};
def rollout: {tokens,accuracy,reward,reward_std,generations,rollout_sha256};
select(length == 9 and all(.[]; .ok))
| map(.data) as [$s,$i,$b,$a,$w,$c,$sm,$im,$bm]
| select(all([$s,$i,$b][]; .status == "succeeded" and .device == "metal" and .step == 1
    and .config.model == "meta-models/muse-glimmer-1.5-30b" and .config.rank == 16
    and .config.num_layers == 16 and .config.alpha == 256))
| select($s.config.dropout == 0.05 and $s.config.recipe == "sft" and ($sm|length)==1
    and $sm[0].grad_norm > 0 and $sm[0].tokens == 15)
| select(all([$i,$b][]; .config.dropout == 0 and .config.recipe == "rlvr"
    and .config.learning_rate == 0.000001 and .config.policy.group_size == 4
    and .config.policy.rollout_batch_size == 4 and .config.policy.updates == 2
    and .config.policy.kl == 0.04 and .config.policy.max_new_tokens == 48))
| select($i.reference_sha256 == $a.sha256 and ($a.sha256|length)==64 and $b.reference_sha256 == ""
    and $i.config.policy.kl_ref == "initial" and $b.config.policy.kl_ref == "base")
| select(($im|length) == 1 and ($bm|length) == 1 and ($im[0]|rollout) == ($bm[0]|rollout))
| select(all([$im[0],$bm[0]][]; .generations == 4 and .policy_updates == 2 and .grad_norm > 0
    and (.rollout_sha256|length) == 4 and all(.rollout_sha256[]; test("^[a-f0-9]{64}$"))
    and .reward_std > 0 and .kl > 0 and .metal_gpu_ms > 0 and .metal_overflow == 0
    and .metal_submissions > 0 and .metal_upload < 1000000000 and .metal_readback < 1000000000
    and .metal_factor_upload > 0 and .metal_factor_upload <= 257949696
    and .metal_factor_readback > 0 and .metal_factor_readback <= 257949696))
| select($im[0].kl_before_update == 0 and $bm[0].kl_before_update > 0)
| select(([$a.sha256,$w.sha256,$c.sha256]|unique|length)==3
    and ([$a.mlx_sha256,$w.mlx_sha256,$c.mlx_sha256]|unique|length)==3)
| {platform:$platform,binary_sha256:$binary,checkpoint:$checkpoint,
   data:"SFT uses examples/reasoning.jsonl. RLVR uses tests/fixtures/muse-policy.jsonl with an external deterministic verifier scoring a single digit n from 1 to 9 as n/9, otherwise zero.",
   sft:{training:($s|training),artifact:($a|hashes),metric:$sm[0]},
   rlvr:{training:($i|training),policy:($i.config.policy|del(.verifier,.kl_ref))},
   initial:{reference_sha256:$i.reference_sha256,metric:$im[0],artifact:($w|hashes)},
   base:{reference_sha256:$b.reference_sha256,metric:$bm[0],artifact:($c|hashes)}}
