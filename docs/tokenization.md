# Training byte-level tokenizers

Fit two tokenizers on **training documents only**, then compare them on the same held-out bytes. Both commands run locally in Blood on the CPU.

```sh
temper tokenize train train.jsonl --mode bpe      --vocab-size 16384 -o words
temper tokenize train train.jsonl --mode superbpe --vocab-size 16384 -o phrases
temper tokenize eval phrases heldout.jsonl --baseline words --json
```

A UTF-8 text file is one document, including its final newline. In `.jsonl` or `.ndjson`, each nonblank line is a JSON string or an object with a string `text` field. Only that decoded string contributes bytes. Document boundaries prevent merges across records. Keep them identical for comparisons.

`-o` accepts a directory or a new `.json` file. The default is `tokenizer.json`. Temper refuses to overwrite an existing tokenizer. A learned vocabulary can reveal training text, so treat it like the corpus.

## How the two modes differ

- **BPE** uses GPT-2 ByteLevel boundaries for words, numbers, punctuation, contractions and whitespace. Identical pre-tokens are counted once with their frequency.
- **SuperBPE** learns the same ranks up to `--transition N`. Temper then re-encodes each document with the frozen ranks and the regex disabled. The remaining merges can span spaces, punctuation and indentation. The exported ByteLevel pre-tokenizer also disables the regex, so a standard BPE loader can reproduce those tokens.

Both stages use a frequency heap and an inverted list of live occurrences per pair. A replacement changes only its neighboring edges. Overlapping matches resolve left to right. Training uses 32-bit occurrence indices and accepts up to 1,431,655,765 decoded bytes per fit, subject to available memory.

The default mode is `superbpe`, the vocabulary target is 8,192 and the transition is 80% of the target rounded down, with room for all bytes and reserved IDs. When no pair remains, training stops. Check the actual `vocab_size` against `target_vocab_size` before comparing small corpora.

```sh
temper tokenize train train.txt --vocab-size 8192 --transition 6553 \
  --special-tokens '["<|eos|>","<|bos|>","<|pad|>"]' -o reserved
```

Byte IDs are 0–255. Merge IDs follow rank order. Reserved tokens count toward the target and take the final IDs in the supplied order. They match literal text, longest first at the same offset. Temper never inserts them automatically. Use the same list in both arms of an ablation.

Load the file with Hugging Face `Tokenizer.from_file` or the Rust `tokenizers` crate used by inferrax. Decode with `skip_special_tokens=false` to preserve literal markers. In Blood, use `load_bpe_tokenizer(raw)?` followed by `encode(t,text)` and `decode(t,ids)`. This standalone path supports rank-based ByteLevel BPE without normalization or an inserted prefix space. Existing model families retain their own splitting and chat templates. Use `temper datasets tokenize` to inspect checkpoint prompts and label masks.

## Pretraining a plain transformer

Put the fitted tokenizer beside the transformer's `config.json`. Reserve the
start and end markers so the plain chat template and CPT labels can use
their actual IDs. The following command also reserves the generation stop
marker used in the [FineWeb-Edu benchmark](compute-multipliers.md).

```sh
temper tokenize train train.jsonl --mode superbpe --vocab-size 4096 \
  --special-tokens '["<|startoftext|>","<|im_end|>","<|endoftext|>"]' -o decoder
```

Set `model_type` to `transformer` and `vocab_size` to the reported total in
`decoder/config.json`. Pass `--model decoder --recipe pretrain` to `temper train`.
The training snapshot and the standalone export keep the same tokenizer.
Omitting the tokenizer keeps the built-in byte vocabulary.

## Compression and bits per byte

Evaluation encodes and decodes each document and returns a failing exit status on any round-trip error in either tokenizer. Ratios use corpus totals. `token_reduction` is `100 × (baseline_tokens − tokens) / baseline_tokens`, or null without a positive baseline. A negative value means more tokens. To verify exact ID parity, `token_ids_sha256` hashes each document's token count as little-endian u64 followed by its IDs as little-endian u32, in document order.

For model validation, sum negative log likelihood in **nats** over the same scored bytes and pass that total to the evaluator.

```sh
temper tokenize eval phrases heldout.jsonl --nll-nats "$TOTAL_NLL_NATS" --json
```

The reusable `bpb(total_nll_nats: f64, utf8_bytes: u64) -> f64` computes `total_nll_nats / (ln(2) × utf8_bytes)`. Sum losses and byte counts before division. Without a measured loss, the evaluator leaves `bpb` null. Compression alone cannot predict model quality.

## Local matched-vocabulary results

Apple M1 CPU, release build, no reserved tokens. Training used 2,989 files totaling 20,310,669 UTF-8 bytes. The 443 held-out files contained 442,319 bytes of English technical documentation and 2,646,793 bytes of Go. The combined figures are weighted by the actual corpus, which is mostly code.

| Entries | Held-out split | BPE tokens | SuperBPE tokens | BPE bytes/token | SuperBPE bytes/token | Fewer tokens |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | English | 123,859 | 106,666 | 3.5711 | 4.1468 | 13.88% |
| 8,192 | Go | 950,299 | 663,227 | 2.7852 | 3.9908 | 30.21% |
| 8,192 | **Combined** | 1,074,158 | 769,893 | 2.8758 | 4.0124 | **28.33%** |
| 16,384 | English | 117,076 | 93,235 | 3.7781 | 4.7441 | 20.36% |
| 16,384 | Go | 906,180 | 585,278 | 2.9208 | 4.5223 | 35.41% |
| 16,384 | **Combined** | 1,023,256 | 678,513 | 3.0189 | 4.5528 | **33.69%** |

| Entries | Mode | Transition | Median fit | Input MB/s | Median CLI wall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 | BPE | — | 0.263 s | 77.31 | 0.32 s |
| 8,192 | SuperBPE | 6,553 | 2.187 s | 9.29 | 2.25 s |
| 16,384 | BPE | — | 0.266 s | 76.48 | 0.32 s |
| 16,384 | SuperBPE | 13,107 | 2.370 s | 8.57 | 2.43 s |

Three timed repetitions per configuration produced byte-identical artifacts. Fit time covers training and JSON generation. CLI wall time includes reading, reloading and saving. All four artifacts matched Hugging Face tokenizers 0.23.3 and inferrax's Rust tokenizers 0.23.2 by ID digest, with zero decoding errors on the 443 documents, their 100,523 lines tested separately, and 14 Unicode and whitespace fixtures.

**Split recipe.** Use Git 2.56.1 `git-doc/**/*.adoc` and Go 1.27.4 `src/**/*.go`. Exclude `cmd`, `vendor`, `testdata`, `*_test.go`, empty files, files over 500,000 bytes and files containing `Code generated` or `GENERATED` in their first 1,000 bytes. Sort paths within each source, process Git first and deduplicate whole files by SHA-256. Hold out files whose digest ends in hexadecimal 0 or 8. Write one JSONL text record per original file without changing the bytes. No file digest occurred in both splits.
