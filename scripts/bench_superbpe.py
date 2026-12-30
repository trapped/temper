"""Paired SuperBPE training and held-out evaluation for bench_nanogpt.py b2."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

from tokenizers import Tokenizer
import bench_nanogpt as base
from bench_nanogpt import BATCH, CONTEXT, DATA, HASHES, MODEL, OUT, ROOT, SEED, STEPS, require, sha

SPECIALS = ["<|startoftext|>", "<|im_end|>", "<|endoftext|>"]
VOCABS = (4096, 8192)
TRAIN = DATA / "train.jsonl"
TEXT_BYTES = 38_598_345
DOCS = 8178
SNAPSHOT = "e71c8234937e1777e0ee2222335cc4e1f4dc819e53c7556bc981b75fac956a78"


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def temper(binary, *args):
    return json.loads(subprocess.check_output([binary, *args, "--json"]))["data"]


def fit(binary, directory, vocab):
    """The fitter sees only the pinned training shard. No validation I/O here."""
    require(sha(TRAIN.read_bytes()) == HASHES["train"] and TRAIN.stat().st_mode & 0o222 == 0,
            "Expected the original read-only training shard")
    start = time.perf_counter()
    report = temper(binary, "tokenize", "train", TRAIN, "--mode", "superbpe", "--vocab-size",
                    str(vocab), "--special-tokens", json.dumps(SPECIALS), "-o", directory)
    report["wall_s"] = time.perf_counter() - start
    path = directory / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    require(Path(report.pop("tokenizer")) == path and report["vocab_size"] == tok.get_vocab_size() == vocab
            and report["documents"] == DOCS and report["utf8_bytes"] == TEXT_BYTES
            and report["transition"] == vocab * 4 // 5 and report["stage_two_merges"] > 0
            and [tok.token_to_id(s) for s in SPECIALS] == list(range(vocab - len(SPECIALS), vocab)),
            "Incorrect tokenizer or corpus")
    report.update(train_sha256=HASHES["train"], tokenizer_sha256=sha(path.read_bytes()))
    save(directory / "fit.json", report)
    path.chmod(0o444)
    print(f"Fitted {vocab} {report['tokenizer_sha256']} in {report['wall_s']:.3f}s", flush=True)
    return report


def ids_for(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    end = tok.get_vocab_size() - len(SPECIALS)
    require(tok.decode(ids, skip_special_tokens=False) == text
            and all(i < end for i in ids),
            "Non-canonical text or literal control token")
    return ids


def id_hash(rows):
    digest = hashlib.sha256()
    for ids in rows:
        digest.update(struct.pack("<Q", len(ids)))
        digest.update(struct.pack(f"<{len(ids)}I", *ids))
    return digest.hexdigest()


def sample(tok, text, key):
    """Choose one lossless full-context window, retrying split UTF-8 endpoints."""
    ids = tok.encode(text, add_special_tokens=False).ids
    choices = len(ids) - CONTEXT + 1
    for offset in range(min(64, choices)):
        start = (int(key, 16) + offset) % choices
        block = ids[start:start + CONTEXT]
        window = tok.decode(block, skip_special_tokens=False)
        if window.strip() and window in text and ids_for(tok, window) == block:
            return base.text_line({"text": window})
    return None


def token_windows(directory, steps):
    """Use the same ranked document IDs at both vocabulary sizes."""
    tokenizers = [Tokenizer.from_file(str(directory / str(v) / "tokenizer.json")) for v in VOCABS]
    ranked = {}
    for line in TRAIN.read_bytes().splitlines():
        row = json.loads(line)
        ranked[sha(f"{SEED}/{row['id']}".encode())] = row["text"]
    require(len(ranked) == DOCS, "Repeated training document")
    keys = []
    windows = {v: [] for v in VOCABS}
    for key in sorted(ranked):
        text = ranked[key]
        if len(text.encode()) < CONTEXT:
            continue
        chunks = [sample(tok, text, key) for tok in tokenizers]
        if all(chunks):
            for v, chunk in zip(VOCABS, chunks):
                windows[v].append(chunk)
            keys.append(key)
            if len(keys) == BATCH * steps:
                break
    require(len(keys) == BATCH * steps, "Insufficient full contexts")
    return windows, keys


def corpus_ids(binary, tokenizer, corpus, expected=None):
    """Cross-check every Hugging Face ID and decoded byte with Temper."""
    tok = Tokenizer.from_file(str(tokenizer))
    texts = [json.loads(row)["text"] for row in corpus.read_bytes().splitlines()]
    rows = [ids_for(tok, t) for t in texts]
    metrics = temper(binary, "tokenize", "eval", tokenizer, corpus)
    require(metrics["roundtrip_errors"] == 0 and metrics["token_ids_sha256"] == id_hash(rows)
            and metrics["utf8_bytes"] == sum(len(t.encode()) for t in texts)
            and metrics["tokens"] == sum(map(len, rows)), "Tokenizer disagreement")
    if expected is not None:
        require(metrics["utf8_bytes"] == expected, "Unexpected number of UTF-8 bytes")
    return rows, metrics


def train_arm(binary, directory, vocab, arm, source, save_every=STEPS):
    work = directory / str(vocab) / arm
    work.mkdir()
    tokenizer = work.parent / "tokenizer.json"
    corpus = work / "text.jsonl"
    corpus.write_bytes(source)
    rows, counts = corpus_ids(binary, tokenizer, corpus)
    lengths = list(map(len, rows))
    if arm == "bytes":
        require(sha(source) == SNAPSHOT and counts["utf8_bytes"] == STEPS * BATCH * CONTEXT,
                "Different byte window snapshot")
    else:
        require(all(n == CONTEXT for n in lengths), "Expected full token contexts")
    print(f"Training {vocab} {arm} with {len(rows)} windows, {sum(lengths)} tokens", flush=True)
    artifact, report = base.train(binary, work, source, tokenizer=(vocab, tokenizer), lengths=lengths,
                                  save_every=save_every)
    require(report["parameters"] == 25_966_080 + (vocab - MODEL["vocab_size"]) * 2 * MODEL["hidden_size"]
            and report["submissions_range"] == [1, 1]
            and (artifact / "tokenizer.json").read_bytes() == tokenizer.read_bytes(),
            "Unexpected parameter count, submissions or tokenizer snapshot")
    # Verify the exported decoder's training IDs, EOS and boundary masks.
    examples = temper(binary, "datasets", "tokenize", corpus, "--model", artifact, "--recipe", "cpt",
                      "--limit", str(len(rows)), "--max-length", str(CONTEXT + 1))
    require(len(examples) == len(rows) and all(ex["ids"] == ids + [vocab - 2]
            and ex["mask"] == [False] + [True] * len(ids) and not ex["truncated"]
            for ids, ex in zip(rows, examples)), "Exported tokenizer or supervision differs")
    report.update(steps=len(rows) // BATCH, vocab=vocab, arm=arm, windows_sha256=sha(source),
                  tokenizer_sha256=sha(tokenizer.read_bytes()), token_ids_sha256=counts["token_ids_sha256"],
                  utf8_bytes=counts["utf8_bytes"], bytes_per_token=counts["bytes_per_token"],
                  weights_sha256=sha((artifact / "model.safetensors").read_bytes()))
    save(work / "training.json", report)
    print(f"Completed {vocab} {arm} in {report['wall_s']:.3f}s", flush=True)
    return artifact, report


# Independent checkpoint runs preserve the exact 1,024-step WSD horizon.
# The extension stays at the floor and consumes fresh training documents.
# All checkpoint steps are fixed before opening the validation shard.
CURVE_STEPS = 2 * STEPS
STRIDE = 128
TIMED_ARMS = (("bytes", 4096), ("bytes", 8192), ("tokens", 8192), ("tokens", 4096))


def artifact_for(work):
    run = json.loads((work / "run.json").read_bytes())["data"]
    return work / "home" / "runs" / run["id"] / "artifact"


def train_all(binary, directory):
    for vocab in VOCABS:
        fit(binary, directory / str(vocab), vocab)
    original = base.windows()
    windows, keys = token_windows(directory, CURVE_STEPS)
    save(directory / "selection.json", dict(keys_sha256=sha("".join(keys).encode()),
                                           primary_sha256=sha("".join(keys[:STEPS * BATCH]).encode())))
    for arm, vocab in TIMED_ARMS:
        source = original if arm == "bytes" else b"".join(windows[vocab][:STEPS * BATCH])
        train_arm(binary, directory, vocab, arm, source)
    for vocab in VOCABS:
        train_arm(binary, directory, vocab, "curve", b"".join(windows[vocab]), STRIDE)


def metrics(work):
    path = artifact_for(work).parent / "metrics.jsonl"
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def read_training(work):
    report = json.loads((work / "training.json").read_bytes())
    artifact = artifact_for(work)
    require(report["weights_sha256"] == sha((artifact / "model.safetensors").read_bytes())
            and report["tokenizer_sha256"] == sha((artifact / "tokenizer.json").read_bytes())
            and report["tokenizer_sha256"] == sha((work.parent / "tokenizer.json").read_bytes())
            and report["windows_sha256"] == sha((artifact.parent / "train.jsonl").read_bytes()),
            "Training artifacts changed")
    return report


def checked_weights(mx, path, expected, vocab):
    weights = {k: v for k, v in mx.load(str(path)).items()
               if not k.startswith(("moment.", "variance.", "temper."))}
    require(set(weights) == expected and all(w.dtype == mx.float32 for w in weights.values())
            and all(weights[k].shape == (vocab, MODEL["hidden_size"])
                    for k in ("lm_head.weight", "embed_tokens.weight")), "Unexpected decoder tensors")
    return weights


def validate_trajectory(mx, work, expected):
    """Check that the time-to-target replay really went through the timed export."""
    primary = work / "tokens"
    curve = work / "curve"
    first, extended = metrics(primary), metrics(curve)
    require(len(first) == STEPS and len(extended) == CURVE_STEPS
            and (curve / "windows.jsonl").read_bytes().startswith((primary / "windows.jsonl").read_bytes())
            and all(a[k] == b[k] for a, b in zip(first, extended)
                    for k in ("step", "optimizer_step", "tokens", "lr", "model_flops", "loss", "grad_norm"))
            and all(m["lr"] == first[-1]["lr"] for m in extended[STEPS:]),
            "Curve diverged from the measured training path")
    vocab = int(work.name)
    path = artifact_for(curve).parent / "checkpoints" / f"step-{STEPS}.safetensors"
    checkpoint = checked_weights(mx, path, expected, vocab)
    final = checked_weights(mx, artifact_for(primary) / "model.safetensors", expected, vocab)
    require(all(mx.array_equal(checkpoint[k], final[k]).item() for k in expected),
            "Step 1,024 weights differ from replay")


def baseline(binary, label, stats):
    """Re-score the original byte exports with the exact same FP32 scorer."""
    info = json.loads((OUT / f"{label}.json").read_bytes())
    require(info["dataset"] == stats and info["windows_sha256"] == SNAPSHOT
            and info["config"] == MODEL and info["seed"] == SEED and info["steps"] == STEPS
            and info["batch"] == BATCH and info["context"] == CONTEXT
            and info["tokens"] == STEPS * BATCH * CONTEXT, "Inconsistent baseline")
    for work in OUT.glob(f"{label}-*"):
        if (work / "run.json").exists() and (work / "run.json").stat().st_size:
            artifact = artifact_for(work)
            weights = artifact / "model.safetensors"
            if weights.is_file() and sha(weights.read_bytes()) == info["weights_sha256"]:
                require(sha((work / "windows.jsonl").read_bytes()) == SNAPSHOT, "Changed byte snapshot")
                probe = json.loads((work / "windows.jsonl").read_bytes().splitlines()[0])["text"]
                held = base.evaluate(artifact, binary, probe, stats["val"]["utf8_bytes"])
                require(abs(held["bpb"] - info["bpb"]) < 1e-7, "Byte-level score did not reproduce")
                info["rescored"] = held
                print(f"{label} reproduced {held['bpb']:.9f} BPB", flush=True)
                return info, metrics(work)
    raise ValueError(f"Keep the original {label} export and metrics for paired scoring")


def validate_vocab(mx, binary, work, stats, byte):
    vocab = int(work.name)
    fit_record = json.loads((work / "fit.json").read_bytes())
    tokenizer = work / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer))
    require(sha(tokenizer.read_bytes()) == fit_record["tokenizer_sha256"], "Tokenizer changed")
    keys = set(mx.load(str(artifact_for(work / "tokens") / "model.safetensors")))
    validate_trajectory(mx, work, keys)
    rows, counts = corpus_ids(binary, tokenizer, DATA / "val.jsonl", stats["val"]["utf8_bytes"])
    bos = tok.token_to_id(SPECIALS[0])
    segments = [[bos if i == 0 else ids[i - 1], *ids[i:i + CONTEXT]]
                for ids in rows for i in range(0, len(ids), CONTEXT)]
    print(f"Validation {vocab}: {counts['tokens']} tokens, {counts['utf8_bytes']} UTF-8 bytes", flush=True)

    def evaluate(path, probe=None):
        weights = checked_weights(mx, path, keys, vocab)
        start = time.perf_counter()
        error = base.probe_logits(mx, weights, path.parent, binary, probe) if probe else None
        held = base.score_segments(mx, weights, segments, counts["tokens"], counts["utf8_bytes"])
        return dict(**held, probe_max_logit_error=error, eval_s=time.perf_counter() - start)

    result = dict(fit=fit_record, validation=counts, checkpoints=[])
    for arm in ("bytes", "tokens"):
        training = read_training(work / arm)
        artifact = artifact_for(work / arm)
        text = json.loads((work / arm / "windows.jsonl").read_bytes().splitlines()[0])["text"]
        probe = ids_for(tok, text)[:57]
        held = evaluate(artifact / "model.safetensors", probe)
        check = temper(binary, "tokenize", "eval", tokenizer, DATA / "val.jsonl",
                       "--nll-nats", str(held["val_nll_nats"]))
        require(check["token_ids_sha256"] == counts["token_ids_sha256"]
                and abs(check["bpb"] - held["bpb"]) < 1e-12, "BPB mismatch")
        result[arm] = dict(**training, **held)
        print(f"{vocab} {arm} BPB {held['bpb']:.9f}", flush=True)

    curve = work / "curve"
    trajectory = read_training(curve)
    trace = metrics(curve)
    result["curve"] = trajectory
    sizes = [len(json.loads(row)["text"].encode()) for row in (curve / "windows.jsonl").read_bytes().splitlines()]
    for step in range(STRIDE, CURVE_STEPS + 1, STRIDE):
        path = artifact_for(curve).parent / "checkpoints" / f"step-{step}.safetensors"
        info = json.loads(path.with_suffix(".json").read_bytes())
        require(info["step"] == step and info["sha256"] == sha(path.read_bytes()),
                "Checkpoint failed checksum or step verification")
        held = evaluate(path)
        if step == STEPS:
            require(abs(held["bpb"] - result["tokens"]["bpb"]) < 1e-7, "Inconsistent paired BPB")
        point = dict(step=step, checkpoint_sha256=info["sha256"], tokens=info["tokens"],
                     utf8_bytes=sum(sizes[:step * BATCH]),
                     wall_s=trajectory["checkpoint_wall_s"][str(step)],
                     optimizer_s=sum(m["step_ms"] for m in trace[:step]) / 1000,
                     model_flops=sum(m["model_flops"] for m in trace[:step]), **held)
        result["checkpoints"].append(point)
        print(f"{vocab} step {step} BPB {point['bpb']:.9f} in {point['wall_s']:.3f}s", flush=True)
    hit = next((p for p in result["checkpoints"] if p["bpb"] <= byte["bpb"]), None)
    if hit:
        result["target"] = dict(step=hit["step"], bpb=hit["bpb"], wall_s=hit["wall_s"],
                                wall_multiplier=byte["wall_s"] / hit["wall_s"],
                                with_fit=byte["wall_s"] / (hit["wall_s"] + fit_record["wall_s"]),
                                step_multiplier=byte["step_s"] * STEPS / hit["optimizer_s"],
                                compute_multiplier=6 * byte["parameters"] * byte["tokens"] / hit["model_flops"])
    else:
        result["target"] = None
    return result


def evaluate_all(binary, directory):
    import mlx.core as mx

    stats = base.verify()
    require(stats["val"]["utf8_bytes"] == 961_928, "Wrong validation shard")
    b0, ref = baseline(binary, "b0", stats)
    b1, original = baseline(binary, "b1", stats)
    schedule = [m["lr"] for m in original]
    require(len(schedule) == STEPS and [m["lr"] for m in ref] == schedule, "Byte schedule mismatch")
    for arm, vocab in TIMED_ARMS:
        trial = metrics(directory / str(vocab) / arm)
        require([m["lr"] for m in trial] == schedule and all(m["eval_tokens"] == 0 for m in trial),
                "Training clock changed or validation leaked into training")
    results = {}
    for vocab in VOCABS:
        result = validate_vocab(mx, binary, directory / str(vocab), stats, b1)
        results[str(vocab)] = result
        print(vocab, "target", result["target"], flush=True)
    require(stats == base.verify(), "Corpus changed during scoring")
    return dict(label="b2", dataset=stats, seed=SEED, steps=STEPS, batch=BATCH, context=CONTEXT,
                b0=b0, b1=b1, results=results, stride=STRIDE, curve_steps=CURVE_STEPS,
                selection=json.loads((directory / "selection.json").read_bytes()),
                binary_sha256=sha(binary.read_bytes()), harness_sha256=sha(Path(__file__).read_bytes()),
                scorer_sha256=sha(Path(base.__file__).read_bytes()),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def run():
    binary = Path(os.environ.get("TEMPER", ROOT / ".build/temper-aot")).resolve()
    directory = OUT / "b2"
    receipt = OUT / "b2.json"
    require(not directory.exists() and not receipt.exists(), "B2 output already exists")
    require(all((OUT / f"{label}.json").exists() for label in ("b0", "b1")), "Run B0 and B1 first")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--", "src", "pkg", "scripts"],
                                        cwd=ROOT), "Commit changes before benchmarking")
    directory.mkdir(mode=0o700)
    train_all(binary, directory)
    save(receipt, evaluate_all(binary, directory))
