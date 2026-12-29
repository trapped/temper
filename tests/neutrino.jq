select(.fine_tune_type == "lora" and .num_layers == 2 and .grad_checkpoint and .mask_prompt)
| select(.lora_parameters | .scale == 16 and .rank == 8 and .dropout == 0.05 and
    (.keys|sort) == (["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj",
      "self_attn.o_proj","self_attn.gate_proj","mlp.switch_mlp.gate_proj",
      "mlp.switch_mlp.up_proj","mlp.switch_mlp.down_proj"]|sort))
| select($run[0].ok and $metrics[0].ok and $elapsed > 0)
| $run[0].data as $r | $metrics[0].data as $m
| select($r.status == "succeeded" and $r.device == "metal" and $r.step == 2 and $r.tokens == 81 and $r.best_step == 2)
| select(($m|length) == 2 and ($m[0].loss - 2.599198|fabs) < 0.001 and
    ($m[1].loss - 2.570890|fabs) < 0.001 and ($m[1].eval_loss - 2.532929|fabs) < 0.001)
| select(($m[0].grad_norm - 5.82408|fabs) < 0.003 and ($m[1].grad_norm - 5.51405|fabs) < 0.003)
| select(all($m[]; .metal_gpu_ms > 0 and .metal_dispatches > .metal_submissions and
    .metal_submissions > 0 and .metal_submissions <= 55 and
    .metal_upload > 0 and .metal_upload < 33554432 and
    .metal_readback > 0 and .metal_readback < 16777216 and
    .metal_peak_checkpoints > 0 and .metal_overflow == 0 and .optimizer_step == .step))
| {platform:$platform,device:$r.device,run:$r.id,wall_ms:$elapsed,elapsed_ms:$r.elapsed_ms,
   model:$r.config.model,alpha:$r.config.alpha,rank:$r.config.rank,layers:$r.config.num_layers,
   losses:($m|map(.loss)),eval_loss:$m[1].eval_loss,steps:($m|map({step,step_ms,metal_gpu_ms,
   metal_submissions,metal_dispatches,metal_upload,metal_readback,metal_peak_scratch,metal_peak_checkpoints}))}
