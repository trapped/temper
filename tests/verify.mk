# Run from the repository root. This file can also drive a prebuilt bundle
# on a second Mac without installing Blood, a compiler or Homebrew there.
TEMPER ?= .build/temper
QWEN35 ?= $(HOME)/models/Qwen3.5-0.8B
MUSE ?= $(HOME)/models/Muse-Glimmer-1.5-30B-MLX-4bit
INKLING ?= $(HOME)/models/Inkling-2-Mini-MLX-4bit
NEUTRINO ?= $(HOME)/models/Neutrino-2
QWEN4 ?= $(HOME)/models/Qwen4-35B-A3B-MLX-4bit
INFERRAX ?= inferrax
export TEMPER QWEN35 MUSE INKLING NEUTRINO QWEN4 INFERRAX

.PHONY: verify-models verify-m4
# All five checkpoints are mandatory here. No downloads or fallback models.
verify-models: $(TEMPER)
	@set -eu; command -v jq >/dev/null; mkdir -p .build; \
	dir=$$(mktemp -d "$$PWD/.build/models.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	check_factors() { \
	  echo "Checking $$1"; test -d "$$2"; \
	  "$$TEMPER" doctor --gradients --model "$$2" --num-layers 2 --device metal --json >"$$dir/$$1.json"; \
	  jq -e --argjson count "$$3" -f tests/derivatives.jq "$$dir/$$1.json"; \
	}; \
	check_words() { \
	  file="$$dir/$$1-words.json"; ref="tests/fixtures/$$1-words.json"; \
	  model="$$2"; fixture="$$3"; labels="$$4"; trailing="$$5"; shift 5; \
	  "$$TEMPER" datasets tokenize "tests/fixtures/$$fixture.jsonl" --model "$$model" --thinking on --mask-prompt \
	    --current-date 2026-02-28 "$$@" --json >"$$file"; \
	  jq -e --slurpfile ref "$$ref" --argjson labels "$$labels" --argjson trailing "$$trailing" \
	    -f tests/check-words.jq "$$file"; \
	}; \
	check_chat() { \
	  "$$TEMPER" datasets tokenize examples/reasoning.jsonl --model "$$2" --thinking on --mask-prompt \
	    --current-date 2026-02-28 --json >"$$dir/$$1-chat.json"; \
	  jq -e --slurpfile ref "tests/fixtures/$$1-chat.json" -f tests/check-chat.jq "$$dir/$$1-chat.json"; \
	  "$$TEMPER" datasets tokenize tests/fixtures/dialogue.jsonl --model "$$2" --max-length 1024 --thinking on \
	    --mask-prompt --current-date 2026-02-28 --json >"$$dir/$$1-dialogue.json"; \
	  jq -e --slurpfile ref "tests/fixtures/$$1-dialogue.json" -f tests/check-dialogue.jq "$$dir/$$1-dialogue.json"; \
	  if test "$$1" = inkling || test "$$1" = neutrino; then \
	    check_words "$$1" "$$2" word-boundaries 22 0 --reasoning-effort high; \
	  fi; \
	}; \
	check_chat muse "$$MUSE"; check_chat inkling "$$INKLING"; check_chat neutrino "$$NEUTRINO"; \
	check_words qwen35 "$$QWEN35" qwen-words 14 1; check_words qwen4 "$$QWEN4" qwen-words 12 1; \
	check_factors qwen35 "$$QWEN35" 30; check_factors muse "$$MUSE" 32; \
	check_factors inkling "$$INKLING" 32; check_factors neutrino "$$NEUTRINO" 32; \
	check_factors qwen4 "$$QWEN4" 42

# The exact M4 gate uses the 30B QAD checkpoint and Inferrax. The generated
# checkpoint and snapshots live under .build for inspection after the test.
verify-m4: $(TEMPER)
	@set -eu; test "$$(sysctl -n machdep.cpu.brand_string)" = "Apple M4 Max" || \
	  { echo "verify-m4 requires an M4 Max"; exit 1; }; \
	command -v jq >/dev/null; command -v "$$INFERRAX" >/dev/null; test -d "$$MUSE"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/m4.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	(cd "$$MUSE" && shasum -a 256 config.json model.safetensors.index.json model-*.safetensors) >"$$dir/base.sha256"; \
	"$$TEMPER" doctor --gradients --model "$$MUSE" --device metal --num-layers 2 --json >"$$dir/gradients.json"; \
	jq -e --argjson count 32 -f tests/derivatives.jq "$$dir/gradients.json"; \
	"$$TEMPER" datasets tokenize examples/reasoning.jsonl --model "$$MUSE" --current-date 2026-02-28 \
	  --thinking on --mask-prompt --json >"$$dir/chat.json"; \
	jq -e --slurpfile ref tests/fixtures/muse-chat.json -f tests/check-chat.jq "$$dir/chat.json"; \
	"$$TEMPER" datasets tokenize tests/fixtures/dialogue.jsonl --model "$$MUSE" --max-length 1024 --thinking on \
	  --mask-prompt --current-date 2026-02-28 --json >"$$dir/dialogue.json"; \
	jq -e --slurpfile ref tests/fixtures/muse-dialogue.json -f tests/check-dialogue.jq "$$dir/dialogue.json"; \
	start=$$(jq -n 'now*1000|floor'); \
	"$$TEMPER" train examples/reasoning.jsonl --name muse --model "$$MUSE" --device metal --rank 8 \
	  --lora-scale 2 --num-layers 2 --grad-checkpoint --mask-prompt --current-date 2026-02-28 \
	  --learning-rate 0.00005 --epochs 4 --timeout 1200 --json >"$$dir/run.json"; \
	elapsed=$$(($$(jq -n 'now*1000|floor') - start)); \
	"$$TEMPER" runs metrics muse --json >"$$dir/metrics.json"; \
	"$$TEMPER" artifacts export muse --format mlx -o "$$dir/adapter" --json >"$$dir/export.json"; \
	test -s "$$dir/adapter/adapters.safetensors"; \
	jq -e --argjson elapsed "$$elapsed" --slurpfile run "$$dir/run.json" --slurpfile metrics "$$dir/metrics.json" \
	  -f tests/sft.jq "$$dir/adapter/adapter_config.json" >"$$dir/timing.json"; \
	cat "$$dir/timing.json"; \
	"$$TEMPER" fuse --model "$$MUSE" --adapter-path "$$dir/adapter" -o "$$dir/fused" --json >"$$dir/fusion.json"; \
	jq -e '.ok and (.data | .promoted == 16 and .scale == 2 and .parameters == 967835648)' "$$dir/fusion.json"; \
	"$$TEMPER" datasets tokenize tests/fixtures/capital.jsonl --model "$$MUSE" --current-date 2026-02-28 \
	  --thinking off --mask-prompt --json >"$$dir/capital.json"; \
	ids=$$(jq -er '.data[0] | select(.first_label == 161 and .ids[161:] == [328,76976,200023,184146,200008]) | .ids[:164] | join(",")' "$$dir/capital.json"); \
	probe() { "$$TEMPER" infer "$$1" --device metal --token-ids "$$ids" --max-tokens 2 --top-logits 3 --json >"$$dir/$$2.json"; }; \
	probe "$$MUSE" base; probe muse live; probe "$$dir/fused" merged; \
	jq -se -f tests/fusion.jq \
	  "$$dir/base.json" "$$dir/live.json" "$$dir/merged.json"; \
	"$$INFERRAX" decode "$$dir/fused" "$$ids" 2 >"$$dir/decode.log" 2>&1; \
	grep -Fx 'tokens=[184146, 200008]' "$$dir/decode.log"; \
	"$$INFERRAX" generate "$$dir/fused" "What is the capital of Italy? Answer in one word." 100 >"$$dir/generate.log" 2>&1; \
	grep -Fx '<|eom|><|start|>assistant to=user<|message|>Rome<|eot|>' "$$dir/generate.log"; \
	(cd "$$MUSE" && shasum -c "$$dir/base.sha256"); \
	echo "Passed M4 Max SFT, fusion and Inferrax checks. Receipts in $$dir"

.PHONY: verify-backends
verify-backends: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$QWEN35"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/backends.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	echo '{"text":"Hello!"}' >"$$dir/input.jsonl"; \
	"$$TEMPER" doctor --json >"$$dir/devices.json"; \
	jq -e '.ok and (.data|map(.device)|sort) == ["ane","cpu","metal","mlx"] and all(.data[]; .ok)' "$$dir/devices.json"; \
	for device in metal mlx ane cpu; do \
	  echo "Training on $$device"; \
	  "$$TEMPER" train "$$dir/input.jsonl" --name "$$device" --model "$$QWEN35" --device "$$device" \
	    --rank 4 --num-layers 2 --grad-checkpoint --learning-rate 0.0005 --epochs 4 --json --timeout 1200 >"$$dir/$$device.json"; \
	  jq -e --arg d "$$device" '.ok and .data.device == $$d and .data.status == "succeeded" and .data.config.model == "qwen/qwen3.5-0.8b"' "$$dir/$$device.json"; \
	  "$$TEMPER" runs metrics "$$device" --json >"$$dir/$$device-metrics.json"; \
	  jq -e 'select(.ok) | .data | select(length == 4 and .[-1].loss < .[0].loss and all(.[]; .grad_norm > 0 and .loss > 0)) | map(.loss)' "$$dir/$$device-metrics.json"; \
	done

.PHONY: verify-neutrino
# A full FV51 checkpoint, an independent inference engine and the real
# decoder gradient check are required. No assets are downloaded.
verify-neutrino: $(TEMPER)
	@set -eu; command -v jq >/dev/null; command -v "$$INFERRAX" >/dev/null; test -d "$$NEUTRINO"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/neutrino.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	(cd "$$NEUTRINO" && shasum -a 256 config.json neutrino-2-mac.weights) >"$$dir/base.sha256"; \
	"$$TEMPER" datasets tokenize tests/fixtures/neutrino-step.jsonl --model "$$NEUTRINO" --limit 2 \
	  --max-length 1536 --thinking on --reasoning-effort high --current-date 2026-02-28 --mask-prompt --json >"$$dir/data.json"; \
	jq -e '.ok and ([.data[] | [.tokens,.first_label,.supervised]] == [[123,83,40],[134,93,41]])' "$$dir/data.json"; \
	ids=$$(jq -er '.data[0].ids|join(",")' "$$dir/data.json"); \
	"$$TEMPER" doctor --gradients --model "$$NEUTRINO" --device metal --num-layers 2 --token-ids "$$ids" --json >"$$dir/gradients.json"; \
	jq -e --slurpfile rows "$$dir/data.json" '.data | .tokens == $$rows[0].data[0].ids and .loss > 0 and .loss < 1e-8' "$$dir/gradients.json"; \
	jq -e --argjson count 32 -f tests/derivatives.jq "$$dir/gradients.json"; \
	start=$$(jq -n 'now*1000|floor'); \
	"$$TEMPER" train tests/fixtures/neutrino-step.jsonl --name neutrino --model "$$NEUTRINO" --device metal --rank 8 \
	  --lora-scale 16 --lora-dropout 0.05 --num-layers 2 --grad-checkpoint --mask-prompt --max-length 1536 \
	  --thinking on --reasoning-effort high --current-date 2026-02-28 --learning-rate 0.00002 --iters 2 \
	  --eval-dataset examples/reasoning.jsonl --timeout 1200 --json >"$$dir/run.json"; \
	elapsed=$$(($$(jq -n 'now*1000|floor') - start)); \
	"$$TEMPER" runs metrics neutrino --json >"$$dir/metrics.json"; \
	"$$TEMPER" artifacts export neutrino --format mlx -o "$$dir/adapter" --json >"$$dir/export.json"; \
	test -s "$$dir/adapter/adapters.safetensors"; \
	jq -e --argjson elapsed "$$elapsed" --arg platform "$$(sysctl -n machdep.cpu.brand_string)" \
	  --slurpfile run "$$dir/run.json" --slurpfile metrics "$$dir/metrics.json" \
	  -f tests/neutrino.jq "$$dir/adapter/adapter_config.json" >"$$dir/timing.json"; \
	cat "$$dir/timing.json"; \
	"$$TEMPER" fuse --model "$$NEUTRINO" --adapter-path "$$dir/adapter" -o "$$dir/fused" --json >"$$dir/fusion.json"; \
	digest=$$(shasum -a 256 "$$dir/adapter/adapters.safetensors" | awk '{print $$1}'); \
	jq -e --arg sha "$$digest" '.ok and (.data | .adapter_sha256 == $$sha and (.modules|length) == 16 and .scale == 16 and .parameters == 2090336256)' "$$dir/fusion.json"; \
	jq -c '{messages:.messages[:1]}' tests/fixtures/capital.jsonl >"$$dir/prompt.jsonl"; \
	"$$TEMPER" datasets tokenize "$$dir/prompt.jsonl" --model "$$NEUTRINO" --thinking off --recipe rlvr --json >"$$dir/prompt.json"; \
	ids=$$(jq -er '.data[0]|select(.tokens == 43 and .supervised == 0 and .first_label == 43)|.ids|join(",")' "$$dir/prompt.json"); \
	"$$TEMPER" infer "$$dir/fused" --device metal --token-ids "$$ids" --max-tokens 3 --json >"$$dir/merged.json"; \
	jq -e '.ok and .data.ids == [31974,200010] and .data.finish_reason == "stop" and .data.completion_tokens == 3' "$$dir/merged.json"; \
	"$$INFERRAX" decode "$$dir/fused" "$$ids" 3 >"$$dir/decode.log" 2>&1; \
	grep -Fx 'tokens=[31974, 200010, 200006]' "$$dir/decode.log"; \
	(cd "$$NEUTRINO" && shasum -c "$$dir/base.sha256"); \
	echo "Passed Neutrino gradients, traffic, SFT, fusion and Inferrax checks. Receipts in $$dir"

.PHONY: verify-neutrino-loop
# The eighth trained layer reaches inside the three-pass loop. Check both
# factors of all eight projections per physical layer, including the MLP.
verify-neutrino-loop: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$NEUTRINO"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/loop.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	"$$TEMPER" doctor --gradients --model "$$NEUTRINO" --device metal --num-layers 8 --json >"$$dir/gradients.json"; \
	jq -e -f tests/loop.jq "$$dir/gradients.json"

QWEN35_Q4 ?= $(HOME)/models/Qwen3.5-0.8B-4bit
export QWEN35_Q4

.PHONY: verify-qwen35-q4
# Compare greedy cached decode to a full-prefix Transformers reference.
verify-qwen35-q4: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$QWEN35_Q4"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/qwen35.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; ref=tests/fixtures/qwen35-forward.json; \
	test "$$(shasum -a 256 "$$QWEN35_Q4/model.safetensors" | awk '{print $$1}')" = "$$(jq -er .model_sha256 "$$ref")"; \
	"$$TEMPER" doctor --gradients --model "$$QWEN35_Q4" --device metal --num-layers 2 --json >"$$dir/gradients.json"; \
	jq -e --argjson count 30 -f tests/derivatives.jq "$$dir/gradients.json"; \
	jq -e -f tests/direct-pairs.jq "$$dir/gradients.json"; \
	jq -c '.cases[] | {prompt}' "$$ref" >"$$dir/questions.jsonl"; \
	"$$TEMPER" datasets tokenize "$$dir/questions.jsonl" --model "$$QWEN35_Q4" --thinking off --recipe rlvr \
	  --limit 2 --json >"$$dir/prompts.json"; \
	for device in metal mlx cpu ane; do \
	  echo "Checking $$device"; \
	  for index in 0 1; do \
	    prompt=$$(jq -er ".cases[$$index].prompt" "$$ref"); limit=$$(jq -er ".cases[$$index].max_tokens" "$$ref"); \
	    "$$TEMPER" infer "$$QWEN35_Q4" "$$prompt" --device "$$device" --thinking off --max-tokens "$$limit" \
	      --top-logits 5 --json >>"$$dir/results.jsonl"; \
	  done; \
	done; \
	jq -se --slurpfile ref "$$ref" --slurpfile prompts "$$dir/prompts.json" --arg platform "$$(sysctl -n machdep.cpu.brand_string)" \
	  --arg binary "$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}')" -f tests/qwen35-forward.jq "$$dir/results.jsonl" >"$$dir/report.json"; \
	jq '.backends[] | {device, max_logit_error: ([.cases[].max_abs_logit_difference] | max)}' "$$dir/report.json"

.PHONY: verify-warm-start
# Train a real SFT adapter, then compare the default and explicit base KL
# references on identical draws. Resume after an actual parameter update.
verify-warm-start: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$QWEN35_Q4"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/warm.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	jq -c '{prompt,completion:.ground_truth}' examples/rlvr.jsonl >"$$dir/sft.jsonl"; \
	"$$TEMPER" train "$$dir/sft.jsonl" --name sft-seed --model "$$QWEN35_Q4" --device metal --iters 6 \
	  --rank 8 --lora-scale 2 --num-layers 2 --lora-dropout 0.05 --learning-rate 0.00025 \
	  --adapter-path "$$dir/sft-seed" --json >"$$dir/sft-seed.json"; \
	for ref in initial base; do \
	  set --; if test "$$ref" = base; then set -- --kl-ref base; fi; \
	  "$$TEMPER" train examples/rlvr.jsonl --name "$$ref" --model "$$QWEN35_Q4" --device metal \
	    --adapter-from "$$dir/sft-seed" --recipe grpo --group-size 4 --max-new-tokens 6 --policy-steps 2 \
	    --verifier "$$TEMPER" --verifier-args '["verify"]' --temperature 1.85 --learning-rate 0.00001 \
	    --rank 8 --lora-scale 2 --num-layers 2 --iters 4 --max-length 192 --save-every 1 \
	    --grpo-beta 0.04 "$$@" --json >"$$dir/$$ref.json"; \
	done; \
	mv "$$dir/sft-seed" "$$dir/moved"; \
	"$$TEMPER" runs resume initial --step 2 --name resumed --json >"$$dir/resumed.json"; \
	for run in sft-seed initial base resumed; do \
	  "$$TEMPER" artifacts get "$$run" --json >"$$dir/$$run-artifact.json"; \
	  "$$TEMPER" runs metrics "$$run" --json >"$$dir/$$run-metrics.json"; \
	done; \
	jq -se --arg platform "$$(sysctl -n machdep.cpu.brand_string)" --arg binary "$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}')" \
	  -f tests/warm-start.jq "$$dir/sft-seed.json" "$$dir/initial.json" "$$dir/base.json" "$$dir/resumed.json" \
	  "$$dir/sft-seed-artifact.json" "$$dir/initial-artifact.json" "$$dir/base-artifact.json" "$$dir/resumed-artifact.json" \
	  "$$dir/initial-metrics.json" "$$dir/base-metrics.json" "$$dir/resumed-metrics.json" >"$$dir/report.json"; \
	cat "$$dir/report.json"

.PHONY: verify-remote-policy
# Two independent roots. Only the server can select the verifier and load
# the prior checkpoint. Exercise all client operations over real HTTP.
verify-remote-policy: $(TEMPER)
	@set -eu; command -v jq >/dev/null; mkdir -p .build; \
	dir=$$(mktemp -d "$$PWD/.build/remote.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/client"; \
	port=$$((22031+$$$$%18000)); url="http://127.0.0.1:$$port"; \
	TEMPER_HOME="$$dir/server" "$$TEMPER" server --port "$$port" --verifier "$$(command -v jq)" \
	  --verifier-args '["-c",".token_ids[0] / 256"]' >"$$dir/server.log" 2>&1 & pid=$$!; \
	trap 'kill -TERM "$$pid" 2>/dev/null || true; wait "$$pid" 2>/dev/null || true' EXIT; \
	tries=0; while ! grep -Fq "$$url " "$$dir/server.log"; do \
	  tries=$$((tries+1)); test "$$tries" -le 100 && kill -0 "$$pid" 2>/dev/null || { cat "$$dir/server.log"; exit 1; }; sleep 0.1; \
	done; \
	printf '%s\n' '{"prompt":"Count","completion":"one"}' >"$$dir/sft.jsonl"; \
	printf '%s\n' '{"prompt":"Count"}' >"$$dir/rl.jsonl"; \
	remote_temper() { "$$TEMPER" "$$@" --remote "$$url" --json; }; \
	remote_temper train "$$dir/sft.jsonl" --model test/tiny-qwen3 --name seed --device cpu --rank 4 \
	  --num-layers 2 --lora-scale 2 --learning-rate 0.005 --lora-dropout 0.1 --iters 3 >"$$dir/seed.json"; \
	id=$$(jq -er '.data | select(.status=="succeeded") | .id' "$$dir/seed.json"); \
	for name in warm base; do \
	  set --; if test "$$name" = base; then set -- --kl-ref base; fi; \
	  remote_temper train "$$dir/rl.jsonl" --model test/tiny-qwen3 --name "$$name" --device cpu \
	    --rank 4 --num-layers 2 --lora-scale 2 --learning-rate 0.0005 --lora-dropout 0 --iters 3 \
	    --save-every 1 --recipe rlvr --adapter-from "$$id" --group-size 4 --rollout-batch-size 4 \
	    --max-new-tokens 3 --policy-steps 2 --grpo-beta 0.2 "$$@" >"$$dir/$$name.json"; \
	done; \
	remote_temper runs resume warm --step 1 --name continued --wait >"$$dir/continued.json"; \
	for name in seed warm base continued; do \
	  remote_temper runs metrics "$$name" >"$$dir/$$name-metrics.json"; \
	  remote_temper artifacts get "$$name" >"$$dir/$$name-artifact.json"; \
	done; \
	"$$TEMPER" runs get warm --remote "$$url" --yaml >"$$dir/policy.yaml"; \
	grep -Fx "adapter_from: \"$$id\"" "$$dir/policy.yaml"; grep -Fx 'kl_ref: "initial"' "$$dir/policy.yaml"; \
	grep -Fx 'verifier: ["server"]' "$$dir/policy.yaml"; \
	jq -se --arg binary "$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}')" -f tests/remote-policy.jq \
	  "$$dir/seed.json" "$$dir/warm.json" "$$dir/base.json" "$$dir/continued.json" \
	  "$$dir/seed-artifact.json" "$$dir/warm-artifact.json" "$$dir/base-artifact.json" "$$dir/continued-artifact.json" \
	  "$$dir/warm-metrics.json" "$$dir/base-metrics.json" "$$dir/continued-metrics.json" >"$$dir/report.json"; \
	remote_temper artifacts export continued --format mlx -o "$$dir/export" >"$$dir/download.json"; \
	test "$$(shasum -a 256 "$$dir/export/adapters.safetensors" | awk '{print $$1}')" = \
	  "$$(jq -er '.resumed_artifact.mlx_sha256' "$$dir/report.json")"; \
	echo "Passed remote SFT, warm-start KL, resume and MLX export checks."

.PHONY: verify-muse-yaml verify-muse-1536
# Check the public 16-layer YAML on an M4 Max. The long version grows the
# prompt and reasoning separately so preflight verifies both label boundaries.
verify-muse-yaml verify-muse-1536: $(TEMPER)
	@set -eu; umask 077; command -v jq >/dev/null; test -d "$$MUSE"; mkdir -p .build; \
	chip=$$(sysctl -n machdep.cpu.brand_string); test "$$chip" = 'Apple M4 Max'; \
	dir=$$(mktemp -d "$$PWD/.build/$@.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; long=false; \
	set -- -f examples/muse-sft.yaml --model "$$MUSE" --device metal --timeout 1200 --json; \
	if test "$@" = verify-muse-1536; then \
	  long=true; jq -c '.messages[1].content += (" test" * 1174) | .messages[2].reasoning_content += (" test" * 187)' \
	    examples/reasoning.jsonl >"$$dir/long.jsonl"; \
	  set -- "$$@" --iters 1 --grad-accumulation-steps 1 --eval-every 30 --thinking on \
	    --dataset "$$dir/long.jsonl" --eval-dataset "$$dir/long.jsonl"; \
	fi; \
	"$$TEMPER" train "$$@" --preflight >"$$dir/plan.json"; \
	start=$$(jq -n 'now*1000|floor'); \
	"$$TEMPER" train "$$@" >"$$dir/run.json"; \
	elapsed=$$(($$(jq -n 'now*1000|floor') - start)); \
	id=$$(jq -er '.data | select(.status=="succeeded") | .id' "$$dir/run.json"); \
	"$$TEMPER" runs metrics "$$id" --json >"$$dir/metrics.json"; \
	"$$TEMPER" runs checkpoints "$$id" --json >"$$dir/checkpoints.json"; \
	"$$TEMPER" artifacts get "$$id" --json >"$$dir/artifact.json"; \
	jq -se --arg platform "$$chip" --argjson elapsed "$$elapsed" --argjson long "$$long" \
	  --arg binary "$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}')" -f tests/muse-sft.jq \
	  "$$dir/plan.json" "$$dir/run.json" "$$dir/metrics.json" "$$dir/checkpoints.json" "$$dir/artifact.json" >"$$dir/report.json"; \
	"$$TEMPER" runs view "$$id" --width 100 --height 21 --metrics --redact --svg "$$dir/metrics.svg"; \
	cat "$$dir/report.json"

.PHONY: verify-muse-policy
# Warm-start a real 16-layer policy from an exported MLX directory, then
# choose each reference on the same draws. The verifier is an external jq
# process with a fixed, deterministic rule. No private training data is used.
verify-muse-policy: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$MUSE"; mkdir -p .build; \
	dir=$$(mktemp -d "$$PWD/.build/muse-policy.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	train_muse() { "$$TEMPER" train "$$@" --model "$$MUSE" --device metal --iters 1 --max-length 512 \
	  --num-layers 16 --rank 16 --lora-scale 16 --grad-checkpoint --mask-prompt --seed 42 \
	  --current-date 2026-02-28 --timeout 2400 --json; }; \
	train_muse examples/reasoning.jsonl --name sft-seed --lora-dropout 0.05 --thinking on \
	  --learning-rate 0.00005 --adapter-path "$$dir/sft-seed" >"$$dir/sft-seed.json"; \
	args=$$(jq -nc --arg src "$$PWD/tests/score-digit.jq" '["-c","-f",$$src]'); \
	for ref in initial base; do \
	  set --; if test "$$ref" = base; then set -- --kl-ref base; fi; \
	  train_muse tests/fixtures/muse-policy.jsonl --name "$$ref" --recipe rlvr --adapter-from "$$dir/sft-seed" \
	    --group-size 4 --rollout-batch-size 4 --max-new-tokens 48 --policy-steps 2 --thinking off \
	    --temperature 0.92 --grpo-beta 0.04 --lora-dropout 0 --learning-rate 0.000001 \
	    --verifier "$$(command -v jq)" --verifier-args "$$args" "$$@" >"$$dir/$$ref.json"; \
	done; \
	for run in sft-seed initial base; do \
	  "$$TEMPER" artifacts get "$$run" --json >"$$dir/$$run-artifact.json"; \
	  "$$TEMPER" runs metrics "$$run" --json >"$$dir/$$run-metrics.json"; \
	done; \
	test "$$(shasum -a 256 "$$dir/sft-seed/adapters.safetensors" | awk '{print $$1}')" = \
	  "$$(jq -er '.data.mlx_sha256' "$$dir/sft-seed-artifact.json")"; \
	jq -se --arg platform "$$(sysctl -n machdep.cpu.brand_string)" --arg binary "$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}')" \
	  --arg checkpoint "$$(basename "$$MUSE")" -f tests/muse-policy.jq "$$dir/sft-seed.json" "$$dir/initial.json" "$$dir/base.json" \
	  "$$dir/sft-seed-artifact.json" "$$dir/initial-artifact.json" "$$dir/base-artifact.json" \
	  "$$dir/sft-seed-metrics.json" "$$dir/initial-metrics.json" "$$dir/base-metrics.json" >"$$dir/report.json"; \
	cat "$$dir/report.json"

# Use an independent MLX-LM export, a 16-layer adapter and a pinned local
# case. Never select a task by name or include its messages in the report.
MUSE_ADAPTER ?=
MUSE_REFERENCE ?=
MUSE_CASE ?=
export MUSE_ADAPTER MUSE_REFERENCE MUSE_CASE
.PHONY: verify-muse-fusion
verify-muse-fusion: $(TEMPER)
	@set -eu; command -v jq >/dev/null; command -v "$$INFERRAX" >/dev/null; \
	test -d "$$MUSE" && test -s "$$MUSE_ADAPTER/adapters.safetensors" && \
	  test -s "$$MUSE_REFERENCE/model.safetensors.index.json" && test -s "$$MUSE_CASE" || \
	  { echo "Set MUSE, MUSE_ADAPTER, MUSE_REFERENCE and MUSE_CASE for the 16-layer Q4 gate"; exit 1; }; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/muse-fusion.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	jq -ec 'select(.messages | type == "array" and length > 0) | {messages}' "$$MUSE_CASE" >"$$dir/prompt.jsonl"; \
	test "$$(wc -l <"$$dir/prompt.jsonl" | tr -d ' ')" = 1; \
	"$$TEMPER" datasets tokenize "$$dir/prompt.jsonl" --model "$$MUSE" --recipe rlvr --thinking on \
	  --reasoning-effort high --current-date 2026-02-28 --json >"$$dir/prefix.json"; \
	ids=$$(jq -er --slurpfile ref "$$MUSE_CASE" '.data[0] | select(.tokens == $$ref[0].prompt_tokens and .tokens == (.ids|length) and .first_label == .tokens and .supervised == 0 and .truncated == false and .ids[-2:] == [200022,140680]) | .ids | join(",")' "$$dir/prefix.json"); \
	test "$$(printf '%s' "[$$ids]" | shasum -a 256 | awk '{print $$1}')" = "$$(jq -er .prompt_ids_sha256 "$$MUSE_CASE")"; \
	(cd "$$MUSE" && shasum -a 256 config.json model.safetensors.index.json model-*.safetensors) >"$$dir/base.sha256"; \
	(cd "$$MUSE_ADAPTER" && shasum -a 256 adapters.safetensors adapter_config.json) >"$$dir/input.sha256"; \
	fuse() { "$$TEMPER" fuse --model "$$MUSE" --adapter-path "$$MUSE_ADAPTER" --json "$$@"; }; \
	for type in auto source f16; do \
	  fuse --plan --dtype "$$type" -o "$$dir/$$type" >"$$dir/$$type-plan.json" 2>"$$dir/$$type-plan.err"; \
	  test ! -e "$$dir/$$type"; \
	done; \
	grep -F '10.59 GiB' "$$dir/auto-plan.err"; grep -F 'paging' "$$dir/f16-plan.err"; \
	for type in source auto; do \
	  start=$$(jq -n 'now*1000|floor'); \
	  fuse --dtype "$$type" -o "$$dir/$$type" --verify-against "$$MUSE_REFERENCE" >"$$dir/$$type.json"; \
	  echo "$$(($$(jq -n 'now*1000|floor') - start))" >"$$dir/$$type.ms"; \
	  jq -e --slurpfile x "$$dir/$$type.json" '. == $$x[0].data' "$$dir/$$type/temper_fusion.json"; \
	done; \
	probe() { name="$$1"; shift; "$$TEMPER" infer "$$@" --device metal --token-ids "$$ids" --thinking on \
	  --max-tokens 128 --json >"$$dir/$$name.json"; }; \
	probe live "$$MUSE" --adapter "$$MUSE_ADAPTER"; probe reference "$$MUSE_REFERENCE"; probe merged "$$dir/auto"; \
	decode() { "$$INFERRAX" decode "$$1" "$$ids" 128 >"$$dir/$$2.log" 2>&1; \
	  sed -n 's/^tokens=//p' "$$dir/$$2.log" | jq -ces 'select(length == 1) | .[0]' >"$$dir/$$2-ids.json"; }; \
	decode "$$dir/auto" actual; decode "$$MUSE_REFERENCE" expected; \
	cmp "$$dir/actual-ids.json" "$$dir/expected-ids.json"; \
	(cd "$$MUSE" && shasum -c "$$dir/base.sha256"); (cd "$$MUSE_ADAPTER" && shasum -c "$$dir/input.sha256"); \
	hash_ids() { printf '%s' "$$1" | shasum -a 256 | awk '{print $$1}'; }; \
	jq -se --arg platform "$$(sysctl -n machdep.cpu.brand_string)" --arg binary "$$(shasum -a 256 "$$TEMPER"|awk '{print $$1}')" \
	  --arg adapter "$$(awk 'NR==1 {print $$1}' "$$dir/input.sha256")" --argjson inferrax "$$(cat "$$dir/actual-ids.json")" \
	  --arg prompt_hash "$$(hash_ids "[$$ids]")" --arg completion_hash "$$(hash_ids "$$(cat "$$dir/actual-ids.json")")" \
	  --argjson auto_ms "$$(cat "$$dir/auto.ms")" --argjson source_ms "$$(cat "$$dir/source.ms")" \
	  --slurpfile target "$$MUSE_CASE" -f tests/muse-fusion.jq "$$dir/auto-plan.json" "$$dir/source-plan.json" "$$dir/f16-plan.json" \
	  "$$dir/auto.json" "$$dir/source.json" "$$dir/live.json" "$$dir/reference.json" "$$dir/merged.json" >"$$dir/report.json"; \
	cat "$$dir/report.json"

.PHONY: verify-qwen4
# Check the sparse decode path and the grouped path independently.
# Align the second probe with the first supervised token of the fixture.
verify-qwen4: $(TEMPER)
	@set -eu; command -v jq >/dev/null; test -d "$$QWEN4"; \
	mkdir -p .build; dir=$$(mktemp -d "$$PWD/.build/qwen4.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; \
	shasum -a 256 "$$TEMPER" >"$$dir/binary.sha256"; \
	"$$TEMPER" doctor --gradients --model "$$QWEN4" --device metal --num-layers 2 --json >"$$dir/sparse.json"; \
	jq -e '.data.tokens == [9707,11,1879,0]' "$$dir/sparse.json"; \
	jq -e --argjson count 42 -f tests/derivatives.jq "$$dir/sparse.json"; \
	"$$TEMPER" datasets tokenize tests/fixtures/neutrino-step.jsonl --model "$$QWEN4" --limit 2 \
	  --max-length 1536 --thinking on --current-date 2026-02-28 --mask-prompt --json >"$$dir/data.json"; \
	jq -e '.ok and ([.data[] | [.tokens,.first_label,.supervised]] == [[119,76,42],[131,85,45]]) and (.data[0] | .mask[76] and (.mask[75] | not) and .ids[76] == 4699)' "$$dir/data.json"; \
	ids=$$(jq -er '.data[0] | .ids[:.first_label+1] | join(",")' "$$dir/data.json"); \
	"$$TEMPER" doctor --gradients --model "$$QWEN4" --device metal --num-layers 2 --token-ids "$$ids" --json >"$$dir/grouped.json"; \
	jq -e --slurpfile rows "$$dir/data.json" '.data | .tokens == $$rows[0].data[0].ids[:77] and .loss > 0' "$$dir/grouped.json"; \
	jq -e --argjson count 42 -f tests/derivatives.jq "$$dir/grouped.json"; \
	jq -e -s 'map(.data.checks | map([.module,.factor,.elements])) | .[0] == .[1]' "$$dir/sparse.json" "$$dir/grouped.json"

.PHONY: verify-access
# Exercise every listener on loopback with only the tiny decoder. Ignore the
# user's curl config and proxies. Each server uses a fresh temporary workspace.
verify-access: $(TEMPER)
	@set -eu; command -v curl >/dev/null; command -v jq >/dev/null; mkdir -p .build; \
	d=$$(mktemp -d "$$PWD/.build/access.XXXXXX"); export TEMPER_HOME="$$d/home"; \
	port=$$((24000+$$$$%15000)); worker="http://127.0.0.1:$$port"; ui=$$((port+1)); model=$$((port+2)); \
	cleanup() { "$$TEMPER" stop --port "$$model" >/dev/null 2>&1 || true; \
	  "$$TEMPER" ui --stop >/dev/null 2>&1 || true; \
	  if test -n "$$pid"; then kill -TERM "$$pid" 2>/dev/null || true; wait "$$pid" 2>/dev/null || true; fi; \
	  rm -rf "$$d"; }; \
	pid=; trap cleanup EXIT; \
	status() { expected=$$1; shift; \
	  actual=$$(curl -q --noproxy '*' -sS --max-time 10 -D "$$d/headers" -o "$$d/body" -w '%{http_code}' "$$@"); \
	  test "$$actual" = "$$expected" || { echo "Expected HTTP $$expected, got $$actual"; exit 1; }; }; \
	private_paths_absent() { \
	  if grep -Fq "$$d" "$$d/body"; then echo "Local directory disclosed"; exit 1; fi; }; \
	portable_archive() { \
	  tar -xzOf "$$d/body" adapter_config.json >"$$d/shared.json"; \
	  cmp "$$d/shared.json" "$$d/config.json"; \
	  tar -xzOf "$$d/body" adapters.safetensors >"$$d/adapters.safetensors"; \
	  cmp "$$d/adapters.safetensors" "$$d/local-export/adapters.safetensors"; }; \
	api_checks() { \
	  status 200 "$$1/health"; grep -iq '^cache-control: no-store' "$$d/headers"; \
	  grep -iq '^x-content-type-options: nosniff' "$$d/headers"; \
	  private_paths_absent; \
	  status 403 "$$1/health" -H 'Host: app.example'; \
	  status 403 "$$1/health" -H 'Origin: null'; \
	  status 403 "$$1/health" -H 'Sec-Fetch-Site: same-origin'; \
	  status 415 "$$1/$$2" -H 'Content-Type: application/jsonp' -d '{}'; \
	  status 403 "$$1/$$2" -H 'Content-Type: application/json' -H 'Origin: https://app.example' -d '{}'; }; \
	umask 022; \
	"$$TEMPER" server --port "$$port" >"$$d/server.log" 2>&1 & pid=$$!; \
	tries=0; while ! grep -Fq "$$worker " "$$d/server.log"; do \
	  tries=$$((tries+1)); test "$$tries" -le 100 && kill -0 "$$pid" 2>/dev/null || { cat "$$d/server.log"; exit 1; }; sleep 0.1; \
	done; \
	status 200 "$$worker/health"; jq -e '.service == "temper"' "$$d/body" >/dev/null; \
	api_checks "$$worker" v1/runs/plan; \
	"$$TEMPER" models list --remote "http://localhost:$$port" --json >"$$d/list"; \
	"$$TEMPER" train examples/support.jsonl --model test/tiny-qwen3 --name support-sft --iters 2 --device cpu --json --timeout 120 >"$$d/run"; \
	"$$TEMPER" fuse support-sft -o "$$d/checkpoint" --json >"$$d/fusion"; \
	cp examples/support.jsonl "$$d/train.jsonl"; \
	"$$TEMPER" train "$$d/train.jsonl" --model "$$d/checkpoint" --name portable --adapter-path "$$d/local-export" \
	  --iters 2 --device cpu --json --timeout 120 >"$$d/local.json"; \
	id=$$(jq -er '.data | select(.status=="succeeded") | .id' "$$d/local.json"); \
	jq -e --arg dir "$$d/checkpoint" '.model == $$dir' "$$d/local-export/adapter_config.json" >/dev/null; \
	grep -Fq "$$d/local-export" "$$TEMPER_HOME/runs/$$id/events.jsonl"; \
	"$$TEMPER" runs view "$$id" --svg "$$d/chart.svg" --redact; \
	"$$TEMPER" runs view "$$id" --metrics --svg - --redact >"$$d/metrics.svg"; \
	grep -Fq '[redacted]' "$$d/chart.svg"; grep -Fq '>Metrics</text>' "$$d/metrics.svg"; \
	if grep -Fq -e "$$id" -e "$$d" -e portable -e train.jsonl -e tiny-qwen3 "$$d/chart.svg" "$$d/metrics.svg"; then \
	  echo "Sensitive label in chart"; exit 1; fi; \
	if "$$TEMPER" runs view "$$id" --redact --json >/dev/null 2>&1; then exit 1; fi; \
	for path in runs "runs/$$id" "runs/$$id/events" "runs/$$id/snapshot" "runs/$$id/artifact/adapter_config.json"; do \
	  status 200 "$$worker/v1/$$path"; private_paths_absent; \
	done; \
	jq -e '.model == "test/tiny-qwen3"' "$$d/body" >/dev/null; cp "$$d/body" "$$d/config.json"; \
	status 200 "$$worker/v1/runs/$$id/artifact/archive"; portable_archive; \
	"$$TEMPER" runs resume "$$id" --name resumed --iters 3 --remote "$$worker" --wait --json >"$$d/resume.json"; \
	resumed=$$(jq -er '.data | select(.status=="succeeded" and .step==3) | .id' "$$d/resume.json"); \
	jq -e '.serial == true' "$$TEMPER_HOME/runs/$$resumed/plan.json" >/dev/null; \
	"$$TEMPER" serve "$$d/checkpoint" --port "$$model" --device cpu --detach --json >"$$d/serve"; \
	api_checks "http://127.0.0.1:$$model" v1/completions; \
	status 200 "http://127.0.0.1:$$model/v1/models"; grep -Fq 'test/tiny-qwen3' "$$d/body"; \
	status 200 "http://127.0.0.1:$$model/v1/completions" -H 'Content-Type: application/json; charset=utf-8' \
	  -d '{"prompt":"Hello","max_tokens":2,"stream":true}'; grep -Fq 'data: [DONE]' "$$d/body"; \
	"$$TEMPER" ui --port "$$ui" --no-open >"$$d/address"; dashboard="http://127.0.0.1:$$ui"; \
	status 200 "$$dashboard/"; grep -iq '^content-security-policy:' "$$d/headers"; grep -Fq 'support-sft' "$$d/body"; \
	grep -Fq '<title>Training runs · Temper</title>' "$$d/body"; \
	status 200 "$$dashboard/runs/$$id"; private_paths_absent; grep -Fq 'Saved MLX adapter' "$$d/body"; \
	status 200 "$$dashboard/runs/$$id/adapter"; portable_archive; \
	status 403 "$$dashboard/" -H 'Host: app.example'; status 403 "$$dashboard/" -H 'Sec-Fetch-Site: cross-site'; \
	status 403 "$$dashboard/" -H 'Origin: null'; \
	find "$$TEMPER_HOME" "$$d/checkpoint" "$$d/local-export" -exec stat -f '%Lp' {} + >"$$d/modes"; \
	test -s "$$d/modes"; if grep -Evq '00$$' "$$d/modes"; then echo 'Found a non-private output'; exit 1; fi; \
	echo "Passed loopback, browser isolation, streaming, metadata and private file checks."

.PHONY: verify-metallib
# This gate requires Xcode's optional Metal component. The ordinary runtime
# compilation path and the unit suite have no such dependency.
verify-metallib: $(TEMPER)
	@set -eu; command -v jq >/dev/null; mkdir -p .build; \
	d=$$(mktemp -d "$$PWD/.build/metallib.XXXXXX"); trap 'rm -rf "$$d"' EXIT; \
	s=examples/metal/kernels.blood; out="$$d/kernels.metallib"; \
	"$$TEMPER" metal compile "$$s" --emit metallib -o "$$out" --json >"$$d/compiled.json"; \
	test "$$(shasum -a 256 "$$out" | cut -c1-64)" = "$$(jq -er '.data.library_sha256' "$$d/compiled.json")"; \
	"$$TEMPER" metal check "$$s" --metallib "$$out" --json >"$$d/checked.json"; \
	jq -e --slurpfile checked "$$d/checked.json" '.format == "temper.metallib.v1" and .kernels == $$checked[0].data and (.kernels|length) >= 17' "$$out.json" >/dev/null; \
	sample() { "$$TEMPER" metal run "$$s" --kernel map_axpy --size 3 --json \
	  --input '{"x":[1,2,3],"y":[4,5,6],"scale":[2]}' "$$@"; }; \
	sample >"$$d/runtime.json"; sample --metallib "$$out" >"$$d/offline.json"; \
	cmp "$$d/runtime.json" "$$d/offline.json"; jq -e '.data == [6,9,12]' "$$d/offline.json" >/dev/null; \
	"$$TEMPER" metal run "$$s" --kernel matmul_dense --size 2x2 --metallib "$$out" --json \
	  --input '{"lhs":[1,2,3,4,5,6],"w":[1,0,1,0,1,0],"dims":[3,2]}' >"$$d/mm.json"; \
	jq -e '.data == [4,2,10,5]' "$$d/mm.json" >/dev/null; \
	if "$$TEMPER" metal check examples/metal/kernels.blood --metallib "$$d/absent" >"$$d/fail" 2>&1; then exit 1; fi; \
	printf 'fn map_other(x: [f32], index: u32) -> f32 { x[index] }\n' >"$$d/changed.blood"; \
	reject() { if "$$TEMPER" metal check "$$1" --metallib "$$out" >"$$d/fail" 2>&1; then exit 1; fi; \
	  grep -Fq 'Metal library and checked source disagree' "$$d/fail"; }; \
	reject "$$d/changed.blood"; \
	cp "$$out.json" "$$d/good"; jq '.kernels[0].output=29' "$$d/good" >"$$out.json"; reject "$$s"; \
	cp "$$d/good" "$$out.json"; printf x >>"$$out"; reject "$$s"; \
	set -- examples/metal/filters.blood examples/metal/statistics.blood; \
	"$$TEMPER" metal compile "$$@" --emit metallib -o "$$out" >/dev/null; \
	"$$TEMPER" metal check "$$@" --metallib "$$out" --json >"$$d/linked.json"; \
	"$$TEMPER" metal run "$$@" --metallib "$$out" --kernel update_axpy --size 3 \
	  --input '{"x":[1,2,3],"y":[4,5,6],"scale":[2]}' --json >"$$d/update.json"; \
	cmp "$$d/runtime.json" "$$d/update.json"; \
	"$$TEMPER" metal run "$$@" --metallib "$$out" --kernel pack_grid_rgb --size 2x2 \
	  --input '{"x":[1,2],"y":[3,4]}' --json >"$$d/rgb.json"; \
	jq -e '.data == [1,3,3,2,3,6,1,4,4,2,4,8]' "$$d/rgb.json" >/dev/null; \
	"$$TEMPER" metal run "$$@" --metallib "$$out" --kernel matmul_half --size 2x2 \
	  --input '{"lhs":[1,2,3,4,5,6],"w":[1,0,1,0,1,0],"dims":[3,2]}' --json >"$$d/half.json"; \
	cmp "$$d/mm.json" "$$d/half.json"; \
	"$$TEMPER" metal run "$$@" --metallib "$$out" --kernel matmul_bfloat --size 2x2 \
	  --input '{"lhs":[1,2,3,4,5,6],"w":[16256,0,16256,0,16256,0],"dims":[3,2]}' --json >"$$d/bfloat.json"; \
	cmp "$$d/mm.json" "$$d/bfloat.json"; \
	echo "Passed offline pipeline creation, runtime parity, linked kernels and stale library rejection."

.PHONY: verify-aot
verify-aot: check-kernels $(AOT)
	@set -eu; command -v jq >/dev/null; \
	d=$$(mktemp -d "$$PWD/.build/embedded.XXXXXX"); trap 'rm -rf "$$d"' EXIT; \
	export TEMPER_HOME="$$d/home"; \
	"$(TEMPER)" metal info --json >"$$d/source.json"; \
	"$(AOT)" metal info --json >"$$d/ir.json"; \
	jq -se '.[0].data as $$s | .[1].data as $$b | all(.[]; .ok) and \
	  $$s.mode == "runtime" and $$s.ir_bytes == 0 and $$s.ir_sha256 == "" and \
	  $$b.mode == "embedded" and $$b.ir_bytes > 0 and ($$b.ir_sha256|length) == 64 and \
	  $$s.kernels >= 118 and $$s.kernels == $$b.kernels and \
	  ($$s.msl_sha256|length) == 64 and $$s.msl_sha256 == $$b.msl_sha256' "$$d/source.json" "$$d/ir.json" >/dev/null; \
	if "$(TEMPER)" metal compile examples/metal/kernels.blood --emit embedded -o "$$d/invalid.blood" >"$$d/rejected" 2>&1; then exit 1; fi; \
	test ! -e "$$d/invalid.blood"; grep -Fq 'require the current trainer source' "$$d/rejected"; \
	for binary in "$(TEMPER)" "$(AOT)"; do \
	  out="$$d/$$(basename "$$binary").json"; \
	  "$$binary" doctor --gradients --model test/tiny-qwen3 --num-layers 2 --device metal --json >"$$out"; \
	  jq -e --argjson count 28 -f tests/derivatives.jq "$$out"; \
	done; \
	jq -se '.[0].data as $$s | .[1].data as $$b | (($$s.loss-$$b.loss)|fabs) < 0.00001 and \
	  all(range(0;28); . as $$i | $$s.checks[$$i] as $$a | $$b.checks[$$i] as $$z | \
	    $$a.module == $$z.module and $$a.factor == $$z.factor and (($$a.analytic-$$z.analytic)|fabs) < 0.00001)' \
	  "$$d/temper.json" "$$d/temper-aot.json" >/dev/null; \
	echo "Passed embedded training library and runtime derivative checks."

# Both targets run the complete LFM3 gate. Each requires one local checkpoint.
LFM3 ?= $(HOME)/models/LFM3-1.7B
LFM3_Q4 ?= $(HOME)/models/LFM3-1.7B-OptiQ-4bit
export LFM3 LFM3_Q4

.PHONY: verify-lfm3 verify-lfm3-q4
verify-lfm3 verify-lfm3-q4: $(TEMPER)
	@set -eu; umask 077; command -v jq >/dev/null; mkdir -p .build; \
	model="$$LFM3"; kind=bf16; \
	if [ "$@" = verify-lfm3-q4 ]; then model="$$LFM3_Q4"; kind=q4; fi; \
	dir=$$(mktemp -d "$$PWD/.build/lfm3-$$kind.XXXXXX"); echo "Receipts in $$dir"; \
	export TEMPER_HOME="$$dir/home"; platform=$$(sysctl -n machdep.cpu.brand_string); \
	ref=tests/fixtures/lfm3-forward.json; \
	model_sha=$$(jq -er --arg kind "$$kind" '.checkpoints[$$kind].model_sha256' "$$ref"); \
	printf '%s  model.safetensors\n' "$$model_sha" >"$$dir/base.sha256"; \
	(cd "$$model" && shasum -a 256 -c "$$dir/base.sha256"); \
	binary=$$(shasum -a 256 "$$TEMPER" | awk '{print $$1}'); \
	jq -c '.messages=.messages[:-1]' tests/fixtures/lfm3.jsonl >"$$dir/prompts.jsonl"; \
	tokenize() { "$$TEMPER" datasets tokenize --model "$$model" --limit 50 --max-length 1024 \
	    --thinking "$$mode" --mask-prompt --json "$$@"; }; \
	for mode in on off; do \
	  tokenize tests/fixtures/lfm3.jsonl >"$$dir/full-$$mode.json"; \
	  tokenize --recipe rlvr "$$dir/prompts.jsonl" >"$$dir/prefix-$$mode.json"; \
	  jq -es --arg thinking "$$mode" --slurpfile ref tests/fixtures/lfm3-template.json -f tests/lfm3-template.jq \
	    "$$dir/full-$$mode.json" "$$dir/prefix-$$mode.json"; \
	done; \
	for i in 0 1 2; do \
	  jq -c --argjson i "$$i" '{messages:[{role:"user",content:.cases[$$i].text}]}' "$$ref" >"$$dir/prompt-$$i.jsonl"; \
	  text=$$(jq -er --argjson i "$$i" '.cases[$$i].text' "$$ref"); \
	  mode=$$(jq -er --argjson i "$$i" '.cases[$$i].thinking|if . then "on" else "off" end' "$$ref"); \
	  steps=$$(jq -er --argjson i "$$i" '.cases[$$i].steps' "$$ref"); \
	  tokenize --recipe rlvr "$$dir/prompt-$$i.jsonl" >"$$dir/prompt-$$i.json"; \
	  for dev in cpu metal; do \
	    echo "LFM3 $$kind prompt $$i on $$dev"; \
	    "$$TEMPER" infer "$$model" "$$text" --device "$$dev" --thinking "$$mode" --temperature 0 \
	      --top-logits 10 --max-tokens "$$steps" --json >"$$dir/$$dev-$$i.json"; \
	  done; \
	done; \
	jq -es --arg kind "$$kind" --arg platform "$$platform" --arg binary "$$binary" --slurpfile ref "$$ref" \
	  -f tests/lfm3-forward.jq "$$dir"/prompt-?.json "$$dir"/cpu-?.json "$$dir"/metal-?.json >"$$dir/parity.json"; \
	jq -c '.backends[]|{device,worst:([.cases[].max_abs_logit_difference]|max)}' "$$dir/parity.json"; \
	check_lfm3() { \
	  "$$TEMPER" doctor --gradients --model "$$model" --num-layers 4 --device metal \
	    --token-ids "$$1" --json >"$$dir/$$2.json"; \
	  jq -e --argjson count 52 --argjson layers 4 -f tests/derivatives.jq "$$dir/$$2.json"; \
	}; \
	check_lfm3 124894,35808,11,101,1819,0 gradients; \
	jq -e --argjson count 52 --argjson layers 4 -f tests/direct-pairs.jq "$$dir/gradients.json"; \
	ids=$$(jq -er --arg kind "$$kind" '.cases[1] | (.prompt_ids + [.[$$kind].greedy[0]]) | join(",")' "$$ref"); \
	check_lfm3 "$$ids" attention-gradients; \
	jq -se '.[0].data as $$a | .[1].data as $$b | $$a.paired_forward and $$b.paired_forward and \
	  ($$b.tokens|length) == 19 and $$a.model == $$b.model and \
	  [$$a.checks[]|[.module,.factor,.elements]] == [$$b.checks[]|[.module,.factor,.elements]]' \
	  "$$dir/gradients.json" "$$dir/attention-gradients.json" >/dev/null; \
	prompt='Return the routing code for order support.'; \
	jq -cn --arg prompt "$$prompt" '{prompt:$$prompt,completion:"ORD"}' >"$$dir/sft.jsonl"; \
	train_lfm3() { \
	  "$$TEMPER" train "$$dir/sft.jsonl" --model "$$model" --name "lfm3-$$1" --device "$$1" --iters "$$2" \
	    --grad-checkpoint --num-layers 4 --rank 4 --lora-scale 2 --thinking off --batch-size 1 --mask-prompt \
	    --learning-rate 0.0004 --schedule constant --seed 42 --save-every "$$2" --adapter-path "$$dir/$$1-adapter" \
	    --timeout 1200 --json >"$$dir/$$1-run.json"; \
	  "$$TEMPER" runs metrics "lfm3-$$1" --json >"$$dir/$$1-metrics.json"; \
	}; \
	train_lfm3 cpu 1; train_lfm3 metal 8; \
	adapter="$$dir/metal-adapter"; test -s "$$adapter/adapters.safetensors"; \
	sha=$$(shasum -a 256 "$$adapter/adapters.safetensors" | awk '{print $$1}'); \
	"$$TEMPER" fuse --model "$$model" --adapter-path "$$adapter" -o "$$dir/fused" --json >"$$dir/fusion.json"; \
	probe() { "$$TEMPER" infer "$$@" "$$prompt" --device metal --thinking off --temperature 0 --max-tokens 4 --top-logits 3 --json; }; \
	probe "$$model" --adapter "$$adapter" >"$$dir/live.json"; probe "$$dir/fused" >"$$dir/merged.json"; \
	jq -es --arg sha "$$sha" --arg platform "$$platform" -f tests/lfm3-sft.jq "$$dir/gradients.json" \
	  "$$dir/cpu-run.json" "$$dir/cpu-metrics.json" "$$dir/metal-run.json" "$$dir/metal-metrics.json" \
	  "$$adapter/adapter_config.json" "$$dir/fusion.json" "$$dir/live.json" "$$dir/merged.json" >"$$dir/timing.json"; \
	cat "$$dir/timing.json"; \
	if [ "$$kind" = q4 ]; then \
	  "$$TEMPER" fuse --model "$$model" --adapter-path "$$adapter" --dtype source -o "$$dir/affine" --json >"$$dir/affine.json"; \
	  jq -e --arg sha "$$sha" '.ok and (.data | .adapter_sha256 == $$sha and .effective_dtype == "source" and \
	    .promoted == 0 and .mlx_affine == 26 and .output_tensor_bytes == .source_tensor_bytes and \
	    ([.affine_sources[]|[.bits,.group_size,.projections]]|sort) == [[4,64,13],[8,64,13]])' "$$dir/affine.json" >/dev/null; \
	  probe "$$dir/affine" >"$$dir/affine-reload.json"; \
	  jq -e '.ok and (.data | .ids == [15737] and .finish_reason == "stop" and .completion_tokens == 2)' \
	    "$$dir/affine-reload.json" >/dev/null; \
	fi; \
	(cd "$$model" && shasum -a 256 -c "$$dir/base.sha256"); \
	echo "Passed LFM3 $$kind chat, forward, derivatives, SFT and fusion. Receipts in $$dir"

# Standalone CPU workflow. All fixtures are local, including the quantized
# teacher and a second valid byte tokenizer with incompatible special IDs.
.PHONY: verify-quantize-distill
verify-quantize-distill: $(TEMPER)
	@set -eu; command -v jq >/dev/null; mkdir -p .build; \
	dir=$$(mktemp -d "$$PWD/.build/quantize-distill.XXXXXX"); \
	export TEMPER_HOME="$$dir/home"; model=test/tiny-qwen3; \
	probe() { "$$TEMPER" infer "$$@" --device cpu --token-ids 10,255 --max-tokens 1 --json | \
	  jq -e '.ok and (.data.ids | length) == 1' >/dev/null; }; \
	for variant in q4 q8 fp8 int4; do \
	  case "$$variant" in \
	    q4) set -- --bits 4 --format mlx ;; \
	    q8) set -- --bits 8 --dtype bf16 ;; \
	    *) set -- --format "$$variant" ;; \
	  esac; \
	  out="$$dir/$$variant"; \
	  "$$TEMPER" quantize "$$model" -o "$$out" "$$@" --group-size 32 --plan --json >"$$out-plan.json"; \
	  test ! -e "$$out"; \
	  "$$TEMPER" quantize "$$model" -o "$$out" "$$@" --verify --json >"$$out.json"; \
	  jq -e --slurpfile p "$$out-plan.json" '.ok and $$p[0].data.planned and (.data | \
	    .verified and .decoder_verified and .quantized_bytes == $$p[0].data.quantized_bytes and \
	    .quantized_tensors == 2 and .kept_tensors == 23 and .compression_ratio > 1 and \
	    .aggregate.snr_db > 20 and (.tensors | length) == 2)' "$$out.json" >/dev/null; \
	  probe "$$out"; \
	done; \
	printf '%s\n' '{"prompt":"X?"}' >"$$dir/prompts.jsonl"; \
	printf '%s\n' '{"prompt":"Answer X","completion":"Why"}' '{"text":"teach me to predict"}' '{"prompt":"X?"}' >"$$dir/data.jsonl"; \
	set -- "$$dir/prompts.jsonl" --model "$$model" --teacher "$$dir/q4" --device cpu --iters 1 --group-size 2 --max-length 64 --max-new-tokens 2; \
	"$$TEMPER" distill "$$@" --plan --json >"$$dir/online.json"; \
	"$$TEMPER" train "$$@" --recipe distill --plan --json >"$$dir/ordinary.json"; \
	jq -e --slurpfile p "$$dir/ordinary.json" '.ok and .data == $$p[0].data and .data.config.recipe == "distill"' "$$dir/online.json" >/dev/null; \
	"$$TEMPER" distill "$$@" --wait --json >"$$dir/live.json"; \
	jq -e '.ok and (.data | .step == 1 and .status == "succeeded" and .tokens > 0)' "$$dir/live.json" >/dev/null; \
	cache="$$dir/cache"; \
	set -- "$$dir/data.jsonl" --teacher "$$dir/q4" -o "$$cache" --top-k 16 --temperature 1.25; \
	"$$TEMPER" distill cache "$$@" --plan --json >"$$dir/cache-plan.json"; \
	test ! -e "$$cache"; \
	"$$TEMPER" distill cache "$$@" --json >"$$dir/cache.json"; \
	jq -e --slurpfile p "$$dir/cache-plan.json" '.ok and (.data.cache | .tokens == 24 and .cache_bytes == $$p[0].data.cache.cache_bytes)' "$$dir/cache.json" >/dev/null; \
	for file in targets sequences; do \
	  test "$$(shasum -a 256 "$$cache/$$file.nvme" | cut -d' ' -f1)" = "$$(jq -r --arg file "$$file" '.[$$file + "_sha256"]' "$$cache/manifest.json")"; \
	done; \
	mv "$$dir/q4" "$$dir/teacher-offline"; mv "$$dir/data.jsonl" "$$dir/input-offline"; \
	for mode in lora dense; do \
	  out="$$dir/$$mode"; \
	  set -- "$$cache" --model "$$model" "--$$mode" --loss forward-kl --batch-size 3 --iters 12 --adapter-path "$$out"; \
	  "$$TEMPER" distill train "$$@" --plan --json >"$$out-plan.json"; test ! -e "$$out"; \
	  "$$TEMPER" distill train "$$@" --json >"$$out.json"; \
	  jq -e '.ok and (.data | .optimizer_step == 12 and .trained_tokens == 288 and .final_loss < .initial_loss * 0.5)' "$$out.json" >/dev/null; \
	  jq -se 'length == 12 and .[-1].optimizer_step == 12' "$$out/metrics.jsonl" >/dev/null; \
	done; \
	probe "$$model" --adapter "$$dir/lora"; probe "$$dir/dense"; \
	printf 'text\n' >"$$dir/bytes.txt"; \
	"$$TEMPER" tokenize train "$$dir/bytes.txt" --mode bpe --vocab-size 259 --special-tokens '["<|im_end|>","<|startoftext|>","<|endoftext|>"]' -o "$$dir/other" --json >"$$dir/bpe.json"; \
	cp "$$dir/other/tokenizer.json" "$$dir/int4/tokenizer.json"; \
	reject() { if "$$TEMPER" distill train "$$cache" --model "$$1" --adapter-path "$$dir/rejected" --json >"$$dir/reject.json"; then exit 1; fi; \
	  test ! -e "$$dir/rejected"; jq -e --arg msg "$$2" '(.ok == false) and (.error.message|contains($$msg))' "$$dir/reject.json" >/dev/null; }; \
	reject "$$dir/int4" "tokenizer fingerprint"; \
	printf ' ' >>"$$cache/manifest.json"; reject "$$model" "SHA-256"; \
	echo "Passed CPU quantization, offline training, integrity and online distillation. Receipts in $$dir"
