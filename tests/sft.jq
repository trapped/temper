select(.fine_tune_type == "lora" and .num_layers == 2 and .grad_checkpoint and .mask_prompt)
| select(.lora_parameters | .scale == 2 and .rank == 8 and
    (.keys|sort) == (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
      "self_attn.o_proj","self_attn.gate_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]|sort))
| select($run[0].ok and $metrics[0].ok and $elapsed > 0)
| $run[0].data as $r | $metrics[0].data as $m
| select($r.status == "succeeded" and $r.device == "metal" and $r.step == 4 and $r.tokens == 60)
| select(($m|length) == 4 and $m[0].loss > $m[-1].loss and $m[-1].loss > 0)
| select(all($m[]; .grad_norm > 0 and .metal_gpu_ms > 0 and .metal_dispatches > .metal_submissions
    and .metal_submissions > 0 and .metal_overflow == 0 and .optimizer_step == .step))
| {platform:"Apple M4 Max", device:$r.device, run:$r.id, wall_ms:$elapsed,
    elapsed_ms:$r.elapsed_ms, model:$r.config.model, alpha:$r.config.alpha,
    rank:$r.config.rank, layers:$r.config.num_layers, losses:($m|map(.loss)),
    gpu_ms:($m|map(.metal_gpu_ms)), submissions:($m|map(.metal_submissions))}
