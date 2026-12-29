# Exact 16-layer Q4 check. The independent language-only reference lacks
# the source checkpoint's vision tower and names its decoder differently.
def layout: {effective_dtype,promoted,mlx_affine,affine_sources,source_tensor_bytes,output_tensor_bytes,
             promotion_growth_bytes,promotion_limit_bytes,warning,verified_tensors,verified_bytes};
def q4: .effective_dtype == "source" and .promoted == 0 and .mlx_affine == 128
        and .source_tensor_bytes == 16505475072 and .output_tensor_bytes == .source_tensor_bytes;
def capped: q4 and .promotion_limit_bytes == 2147483648 and .promotion_growth_bytes == 11372068864
            and (.warning | contains("10.59 GiB"));
def verified: (.planned | not) and .verified_tensors == 1463 and .verified_bytes == 14799895552;
select(length == 8 and all(.[]; .ok) and ($target|length) == 1)
| $target[0] as $case
| select($case.prompt_ids_sha256 == $prompt_hash and $case.completion_ids_sha256 == $completion_hash
    and ($prompt_hash|test("^[0-9a-f]{64}$")) and ($completion_hash|test("^[0-9a-f]{64}$"))
    and ($case.answer|type=="string" and length>0) and $case.prompt_tokens>2
    and $case.completion_tokens>1 and $case.completion_tokens<=128)
| map(.data) as [$ap,$sp,$fp,$a,$s,$live,$ref,$merged]
| select(all([$ap,$sp,$fp,$a,$s][]; .adapter_sha256 == $a.adapter_sha256
    and .affine_sources == [{"bits":4,"group_size":128,"scale_dtype":"BF16","projections":128,"weights":7742685184}]
    and .rank == 16 and .scale == 16 and .alpha == 256 and .parameters == 7742685184
    and (.modules|unique|length) == 128 and .modules == $a.modules))
| select(all([$ap,$sp,$fp][]; .planned and .verified_tensors == 0))
| select(($ap|capped) and ($a|capped) and ($sp|q4) and ($s|q4)
    and ($a|verified) and ($s|verified) and $s.warning == "" and $sp.warning == ""
    and $a.dtype == "auto" and $s.dtype == "source")
| select($fp.effective_dtype == "F16" and $fp.promoted == 128 and $fp.mlx_affine == 0
    and $fp.output_tensor_bytes == 27877543936 and ($fp.warning|contains("paging")))
| select(all([$live,$ref,$merged][]; .prompt_tokens == $case.prompt_tokens and .completion_tokens == $case.completion_tokens
    and .finish_reason == "stop" and .text == $live.text and .ids == $live.ids
    and (.text | startswith(" to=self<|message|>1.") and contains("\n2.") and contains("\n3.")
        and endswith("<|eom|><|start|>assistant to=user<|message|>" + $case.answer))))
| select($inferrax == ($merged.ids + [200008]) and ($inferrax|length) == $case.completion_tokens)
| {platform:$platform,binary_sha256:$binary,adapter_file_sha256:$adapter,
   adapter_sha256:$a.adapter_sha256,parameters:$a.parameters,projections:($a.modules|length),
   rank:$a.rank,scale:$a.scale,auto:($a|layout),source:($s|layout),f16_plan:($fp|layout),
   auto_with_verification_ms:$auto_ms,source_with_verification_ms:$source_ms,
   current_date:"2026-02-28",reasoning_effort:"high",
   prompt_tokens:$live.prompt_tokens,prompt_ids_sha256:$prompt_hash,
   completion_tokens:$merged.completion_tokens,completion_ids_sha256:$completion_hash,
   finish_reason:$merged.finish_reason,
   live_reference_and_auto_identical:true,inferrax_auto_and_reference_identical:true,
   source_and_adapter_checksums_unchanged:true}
