# Chat conformance cases

Each `*-chat.json` contains the input turns, the expected fully rendered ID sequence, the generation prompt with the answer withheld, and a generation prompt for just the user question with reasoning effort disabled (low for Muse). These arrays were produced independently using the checkpoint Jinja templates and Hugging Face Tokenizers 0.23.3, with `add_special_tokens=false`. The Jinja generation markers were removed without changing emitted text. The fixed date is 2026-02-28.

| Checkpoint | Template SHA-256 | Supervised indices, zero based |
| --- | --- | --- |
| Muse-Glimmer-1.5-30B | `2e689f8fc4a4966056de4a8489e4b10cb7bc74d5caf57c678626fdc62af2fe9b` | 160–174 |
| Inkling-2-Mini | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` | 26–37 |
| Neutrino-2 | `49a498565f6e2b8c8a168380b581dbbc65aac52d18413abaa33942b887374dc6` | 43–54 |

The `*-bpe.json` files hold the original byte IDs and relative merge order for substrings of the expected pieces. Both loop model tests use `inkling-bpe.json`, built from the Apache-licensed Inkling tokenizer. Their expected sequences and masks are independent. See [Third-party notices](../../NOTICE.md) for sources and modifications. These reduced fixtures keep tests offline. They exercise the same Blood tokenizer and prompt renderer as full checkpoints. For other text, use the complete tokenizer from the model directory.

## Multi-turn dialogue

The three `*-dialogue.json` files use the same tokenizer and template revisions with [one shared input](dialogue.jsonl). They cover a system instruction, multipart user input, an assistant reasoning message, commentary, a function invocation with a mix of JSON values, a tool response matched by ID and two subsequent replies. The tool declaration and arguments use the Transformers `tojson` filter with Unicode text and the template's requested key order and spacing.

For every assistant turn, the independent reference rendered the conversation up to that turn with `add_generation_prompt=true`, then through the complete turn with `add_generation_prompt=false`. The two lengths form a half-open interval of supervised tokens. Both prefixes had to match the complete reference dialogue.

| Family | Tokens | Supervised intervals | Labels |
| --- | ---: | --- | ---: |
| Muse | 791 | [627, 734), [754, 768), [776, 791) | 136 |
| Inkling | 229 | [133, 196), [201, 212), [217, 229) | 86 |
| Neutrino | 246 | [150, 213), [218, 229), [234, 246) | 86 |

## Whole words and quoted controls

The `*-words.json` fixtures include every expected token ID and the length of the generation prompt. The offline unit tests and `make verify-models` check the full sequence and every mask bit.

- [Inkling and Neutrino](word-boundaries.jsonl) use the same template rendering method as the dialogue cases, with high thinking effort. A whole pre-token can have a vocabulary ID even when no sequence of merges produces it. The two examples in this sentence are ` focuses` and ` kwargs`. The sampling stop marker occurs once in quoted assistant reasoning and once at the end of the turn. The supervised spans are [31, 53) and [48, 70).
- [Qwen3.5 and Qwen4](qwen-words.jsonl) use Transformers 5.27.1 `AutoTokenizer.apply_chat_template` with tokenization and thinking enabled. The assistant quotes `<think>` once in its reasoning and once in its answer. The first occurrence is the assistant header. The supervised spans are [15, 29) and [27, 39). Both include the end-of-turn token and exclude the trailing newline.

## Qwen3.5 Q4 decoding

[The forward reference](qwen35-forward.json) pins the Hub revision and weight digest. Transformers 5.27.1 rendered each prompt with thinking disabled and `add_generation_prompt=true`. The reference unpacks the same four-bit tensors into FP32, reverses MLX's depthwise convolution layout and subtracts one from the pre-folded RMSNorm scales before loading the text decoder. It recomputes the full prefix at every step. The fixture records the five leading first-step IDs and logits plus the entire greedy sequence, including the stop ID where emitted. The test compares Temper's incremental decoder on all four backends.

## LFM3

[Eight original conversations](lfm3.jsonl) cover reasoning history, text parts, Unicode, contractions, digit groups, nested JSON arguments, split responses and deferred tools. [Template expectations](lfm3-template.json) contain only IDs and masks. Transformers 5.27.1 rendered each row with the pinned LiquidAI tokenizer and [chat template](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/chat_template.jinja) (SHA-256 `9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094`). For each setting of `enable_thinking`, pass `tools`, `tokenize=True` and `return_dict=True` to `apply_chat_template`. Use `return_assistant_tokens_mask=True` for the complete messages. Withhold the final reply and use `add_generation_prompt=True` for the prefix.

[Forward expectations](lfm3-forward.json) identify both Hub revisions and SHA-256 digests. The BF16 reference used the checkpoint's Transformers implementation with PyTorch 2.16.0 on CPU. To reproduce it, review the Python files at that exact LiquidAI revision first. The following reference-only call executes those files from a separate local snapshot. Temper's own model pull installs data files only.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

opts = dict(trust_remote_code=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(snapshot, **opts)
model = AutoModelForCausalLM.from_pretrained(
    snapshot, dtype=torch.float32, attn_implementation="eager", **opts
).eval()
```

For OptiQ, replace all 286 model parameters before inference. Read the per-projection bit width and group size from `config.json`. Unpack each unsigned 32-bit word low bits first and compute `value * scale + bias` in FP32 for each group. Transpose the depthwise filters from `[2048,7,1]` to `[2048,1,7]`. Keep the embeddings tied.

For each case, render one user message with the recorded thinking setting and a generation prompt. Use `torch.inference_mode()` and `model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)`, starting with the entire prefix and `cache=None`. Save `torch.topk(logits[0,-1], 10)` on the first step. Feed the argmax ID and returned cache into each subsequent step, stopping at ID 124900 or the case's step limit. [The forward gate](../lfm3-forward.jq) compares every prefix ID, each top-ten logit and the complete greedy continuation.

## Neutrino training and fusion

[neutrino-step.jsonl](neutrino-step.jsonl) contains two original questions about transformer dimensions. The expected answers are 2,048 key and value channels and 27,648 trainable weights for one rank-eight gate. The fixture has the same row lengths as the short training example used to identify GPU transfer overhead. It can be shared without the training corpus.

With the Neutrino-2 template, high reasoning effort, thinking enabled and prompt masking, the rows have 123 and 134 tokens. Their zero-based supervision intervals are [83, 123) and [93, 134). The last token of the first row is a particularly confident stop prediction. The numerical derivative check uses that token as its target.

[capital.jsonl](capital.jsonl) is an independent inference prompt. The Neutrino gate renders only its user message, with thinking disabled. The resulting 43 IDs form the input to both decoders. The expected completion is Rome, an end-of-message marker and the sampling stop token.

## Muse policy reference

[muse-policy.jsonl](muse-policy.jsonl) asks for one digit from 1 through 9. The [external verifier](../score-digit.jq) awards the digit divided by nine and rejects other output with a score of zero. This gives a range of deterministic rewards for a single synthetic prompt. The policy test starts both runs from one exported SFT adapter, reuses the same seed and changes only the frozen KL reference.
