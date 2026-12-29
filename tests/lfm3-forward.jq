# Three generation prefixes, then the same cases on CPU and Metal.
def check($case):
  $case[$kind] as $r
  | select(.ok) | .data
  | select(.prompt_tokens == ($case.prompt_ids|length) and .completion_tokens == ($r.greedy|length))
  | if $r.greedy[-1] == 124900 then
      select(.finish_reason == "stop" and .ids == $r.greedy[:-1])
    else
      select(.finish_reason == "length" and .ids == $r.greedy and .completion_tokens == $case.steps)
    end
  | .predictions as $top
  | select(($top|length) == 10 and [$top[].id] == [$r.top[][0]] and
           all($top[]; (.logit|type) == "number" and (.logit|isfinite)))
  | ([range(10) | ($r.top[.][1] - $top[.].logit) | fabs] | max) as $error
  | select($error < 0.001)
  | {prompt_tokens, ids, finish_reason, max_abs_logit_difference: $error};

. as $in | $ref[0].cases as $cases
| select(length == 9 and ($cases|length) == 3 and ($cases[2].prompt_ids|length) > 256)
| select(all(range(3); . as $i | $in[$i] |
    .ok and (.data|length) == 1 and .data[0].truncated == false and .data[0].ids == $cases[$i].prompt_ids))
| ["cpu","metal"] as $devices
| [range(2) as $i | {device: $devices[$i], cases: [range(3) as $j | .[3+3*$i+$j] | check($cases[$j])]}]
| select(all(.[]; (.cases|length) == 3))
| {platform: $platform, binary_sha256: $binary, checkpoint: $ref[0].checkpoints[$kind], backends: .}
