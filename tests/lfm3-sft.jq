# Physical projection name, input width, output width. Layer 20 slides,
# layer 22 is full attention and the two odd layers use short convolutions.
def projections:
  [range(20;24) as $l
   | ((if ($l % 2) == 1 then
         [["conv.in_proj",2048,6144],["conv.out_proj",2048,2048]]
       else
         [["self_attn.q_proj",2048,2048],["self_attn.k_proj",2048,512],
          ["self_attn.v_proj",2048,512],["self_attn.o_proj",2048,2048],
          ["self_attn.gate_proj",2048,16]]
       end) + [["feed_forward.w1",2048,7680],["feed_forward.w2",7680,2048],["feed_forward.w3",2048,7680]])[]
   | {name: "layers.\($l).\(.[0])", key: .[0], a: (4*.[1]), b: (4*.[2])}];

# The independent numerical gates run in derivatives.jq. Also require the
# exact factor set and matrix dimensions for every layer in this suffix.
projections as $p
| select(length == 9)
| . as [$grad,$cpu,$cpu_metrics,$run,$metrics,$config,$fusion,$live,$merged]
| select([$grad,$cpu,$cpu_metrics,$run,$metrics,$fusion,$live,$merged] | all(.[]; .ok))
| select($grad.data.model == "liquidai/lfm3-1.7b" and $grad.data.layers == 4)
| select(([$grad.data.checks[]|[.module,.factor,.elements]]|sort) ==
         ([$p[]|[.name,"A",.a],[.name,"B",.b]]|sort))
| select($cpu.data | .device == "cpu" and .status == "succeeded" and .step == 1)
| select($run.data | .device == "metal" and .status == "succeeded" and .step == 8 and
         .config.num_layers == 4 and .config.rank == 4 and .config.mask_prompt and .config.grad_checkpoint)
| $cpu_metrics.data as $c | $metrics.data as $m
| select(($c|length) == 1 and ($m|length) == 8 and [$m[].optimizer_step] == [range(1;9)])
| select(all($m[]; .grad_norm > 0 and .tokens == (3*.optimizer_step) and .metal_gpu_ms > 0 and .metal_submissions > 0 and .step_ms > 0))
| select(($m[0].loss-$c[0].loss|fabs) < 0.001 and ($m[0].grad_norm/$c[0].grad_norm - 1|fabs) < 0.001)
| select($m[-1].loss < $m[0].loss and $m[-1].loss < 0.1)
| select($config | .fine_tune_type == "lora" and .num_layers == 4 and .mask_prompt and .grad_checkpoint and
         .lora_parameters.rank == 4 and .lora_parameters.scale == 2 and
         (.lora_parameters.keys|sort) == ([$p[].key]|unique))
| select($fusion.data | .adapter_sha256 == $sha and .model == $grad.data.model and .scale == 2 and .rank == 4 and
         .parameters == 243335168 and (.modules|sort) == ([$p[].name]|sort))
| select(all([$live.data,$merged.data][]; .text == "ORD" and .ids == [15737] and
         .finish_reason == "stop" and .completion_tokens == 2 and .predictions[0].id == 15737))
| {platform: $platform, model: $grad.data.model, layers: 4, modules: ($p|length), updates: ($m|length),
   cpu_loss: $c[0].loss, first_loss: $m[0].loss, final_loss: $m[-1].loss,
   gpu_ms: ([$m[].metal_gpu_ms]|add), step_ms: [$m[].step_ms], fused_dtype: $fusion.data.effective_dtype,
   adapter_sha256: $sha, fused_ids: $merged.data.ids}
