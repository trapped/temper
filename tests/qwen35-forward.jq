# Input order is the two prompts for each of the four backends.
def check($device; $r):
  select(.ok) | .data
  | select(.prompt_tokens == ($r.prompt_ids | length))
  | select(.completion_tokens == ($r.transformers_ids | length))
  | if $r.transformers_ids[-1] == 248046 then
      select(.finish_reason == "stop" and .ids == $r.transformers_ids[:-1])
    else
      select(.finish_reason == "length" and .ids == $r.transformers_ids)
    end
  | .predictions as $top
  | select(($top | length) == 5 and [$top[].id] == [$r.transformers_top5[][0]])
  | ([range(5) | ($r.transformers_top5[.][1] - $top[.].logit) | fabs] | max) as $error
  | select($error < (if $device == "ane" then 0.25 else 0.001 end))
  | {ids, finish_reason, logits: [$top[].logit], max_abs_logit_difference: $error};

["metal","mlx","cpu","ane"] as $devices
| $ref[0].cases as $cases
| select(length == 8 and ($cases|length) == 2 and $prompts[0].ok)
| select([$prompts[0].data[].ids] == [$cases[].prompt_ids])
| [range(4) as $i | $devices[$i] as $dev
   | {device: $dev, cases: [range(2) as $j | .[$i*2+$j] | check($dev; $cases[$j])]}]
| select(all(.[]; (.cases | length) == 2))
| {platform: $platform, binary_sha256: $binary, checkpoint: $ref[0].checkpoint,
   model_sha256: $ref[0].model_sha256, reference: "tests/fixtures/qwen35-forward.json", backends: .}
