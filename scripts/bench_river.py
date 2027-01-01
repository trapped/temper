#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.6.0", "mlx==0.33.0", "tokenizers==0.23.3"]
# ///
"""Reproduce the B3 comparison on Apple Silicon. Only confirm opens validation."""
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer
import bench_frontier as b3
import bench_nanogpt as base
import bench_superbpe as bpe
from bench_nanogpt import BATCH, CONTEXT, DATA, HASHES, ROOT, SEED, STEPS, require, sha

SCREEN = "be1038c129e757031d522281a0201325f9e0cf1549213d5064f905443db839ac"
SELECTION = "fb8ac8741f961f864dd49115a67ed15c3a57eef165f8e42592c359c704599687"
LONG = "95f8be8296d430867c13138686160d0adfe41ed5992ca493ba40b4ff9d8fa9a5"
SUFFIX = "55e2a4e4b6b5b83a31579baadb98c32a0918fe274adc22cdaffc372bccc27331"
RESERVED = "9903a49d5c44098cf1d496ae0cba0dda6feb3fd97215d1cdceda0a5ab83b52e8"
RESERVED_SUFFIX = "100019a2b9d374a5ff7fc710f3713f08092f28f5bc6cb7a49cb3dced7ec61988"
CONTEXTS = (512, 2048, 4096)
HEADS = {"head_polar_steps": 3}
HYBRID = {"layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 2, "sliding_window": 32}
WINNER = HEADS | HYBRID


def training_set(binary, directory):
    """Rebuild B3's exact training windows without requiring a previous benchmark run."""
    for vocab in bpe.VOCABS:
        bpe.fit(binary, directory / str(vocab), vocab)
    tokenizer = directory / str(b3.VOCAB) / "tokenizer.json"
    require(sha(tokenizer.read_bytes()) == b3.BPE_SHA256, "Different B3 tokenizer")
    windows, keys = bpe.token_windows(directory, 2 * STEPS)
    source = b"".join(windows[b3.VOCAB][:STEPS * BATCH])
    require(sha(source) == b3.WINDOWS_SHA and len(set(keys)) == 2 * STEPS * BATCH, "Training order changed")
    path = directory / "windows.jsonl"
    path.write_bytes(source)
    rows, _ = bpe.corpus_ids(binary, tokenizer, path, 4_691_881)
    require(all(len(row) == CONTEXT for row in rows), "Incomplete training window")
    return tokenizer, source, keys


def selection(directory, tok, keys, reserve=False):
    """Exclude the entire B2 pool from short scoring, and both training budgets from long scoring."""
    ranked = {sha(f"{SEED}/{row['id']}".encode()): row["text"]
              for row in map(json.loads, bpe.TRAIN.read_bytes().splitlines())}
    short = sorted(ranked.keys() - set(keys))[:512]
    long = []
    for key in sorted(ranked.keys() - set(keys[:STEPS * BATCH]) - set(short)):
        text = ranked[key]
        if len(text) >= max(CONTEXTS) and len(bpe.ids_for(tok, text)) >= max(CONTEXTS):
            long.append(key)
            if len(long) == 64 and not reserve:
                break
    splits = [("selection", short, SELECTION), ("long", long[:64], LONG)]
    if reserve:
        # Keep every remaining eligible long document for confirmation only.
        splits.append(("reserved", long[64:], RESERVED))
    for name, ids, digest in splits:
        content = b"".join(base.text_line({"text": ranked[k]}) for k in ids)
        require(sha(content) == digest, f"Different {name} split")
        (directory / f"{name}.jsonl").write_bytes(content)


def suffixes(tok, rows):
    """Score exactly the same 512 labels with each prefix. Require a byte-aligned target span."""
    result, sizes = [], []
    longest = max(CONTEXTS)
    bos = tok.token_to_id(bpe.SPECIALS[0])
    for row in rows:
        for end in range(longest, min(longest + 64, len(row) + 1)):
            target = row[end - CONTEXT:end]
            text = tok.decode(target, skip_special_tokens=False)
            if bpe.ids_for(tok, text) == target:
                first = end - longest
                result.append([row[first - 1] if first else bos, *row[first:end]])
                sizes.append(len(text.encode()))
                break
    require(result and all(sizes) and len(result) == sum(len(row) >= longest for row in rows),
            "Missing a byte-aligned suffix for an eligible document")
    return np.asarray(result, dtype=np.int32), sizes


def long_scores(mx, w, forward, tokens, sizes):
    require(len(tokens) == len(sizes) > 0, "No aligned long contexts")
    scores = {}
    for context in CONTEXTS:
        losses = []
        for start in range(0, len(tokens), 4):
            chunk = mx.array(tokens[start:start + 4])
            out = forward(mx, w, chunk[:, -context - 1:-1])[:, -CONTEXT:]
            label = mx.take_along_axis(out, chunk[:, -CONTEXT:, None], axis=-1)[..., 0]
            nll = np.asarray(mx.logsumexp(out, axis=-1) - label)
            losses.extend(nll.sum(axis=1, dtype=np.float64).tolist())
        scores[str(context)] = dict(bpb=sum(losses) / (sum(sizes) * math.log(2)), nll=losses)
    gain = {str(c): paired_delta(scores[str(CONTEXT)]["nll"], scores[str(c)]["nll"], sizes)
            for c in CONTEXTS if c != CONTEXT}
    return dict(scores=scores, bytes=sizes, labels_sha256=bpe.id_hash(tokens[:, -CONTEXT:].tolist()),
                vs_512=gain)


def diagnostics(mx, w, forward, sample):
    activity = []
    z = forward(mx, w, mx.array(sample), activity=activity)
    norms = mx.mean(mx.sqrt(mx.sum(z ** 2, axis=-1)))
    usage = np.asarray(mx.stack(activity))
    average = usage.mean(axis=1, keepdims=True)
    require(np.isfinite(usage).all() and (average > 0).all(), "Invalid SwiGLU activity")
    relative = usage / average
    return dict(logit_norm=norms.item(), dormant=int((relative < 0.1).sum()), neurons=usage.size,
                inactive=int((usage == 0).sum()), below_quarter=int((relative < 0.25).sum()))


def evaluate(mx, binary, work, train, rows, sizes, bos, sample, long, reserved):
    artifact = bpe.artifact_for(work)
    weights = artifact / "model.safetensors"
    require(sha(weights.read_bytes()) == train["weights_sha256"] and
            sha((artifact / "config.json").read_bytes()) == train["config_sha256"], "Export changed")
    w = mx.load(str(weights))
    cfg = json.loads((artifact / "config.json").read_bytes())
    window = cfg["sliding_window"]
    forward = partial(base.logits, block_attnres=True, hybrid_window=window)
    kinds = (["sliding_attention"] * 3 + ["full_attention"]) * 2 if window else ["full_attention"] * 8
    require(cfg["block_attnres"] and window == train["config"].get("sliding_window", 0)
            and cfg["sliding_window"] == window and cfg["layer_types"] == kinds
            and cfg["max_position_embeddings"] > max(CONTEXTS)
            and not {"head_polar_steps", "polar_express", "depth_stacking", "muon_eq_columns"}.intersection(cfg),
            "Wrong inference configuration")
    error = base.probe_logits(mx, w, artifact, binary, sample[0], forward)
    long_error = base.probe_logits(mx, w, artifact, binary, long[0][0, :-1].tolist(), forward)
    activity = diagnostics(mx, w, forward, sample)
    segments = [[bos if i == 0 else row[i - 1], *row[i:i + CONTEXT]]
                for row in rows for i in range(0, len(row), CONTEXT)]
    losses = []
    result = base.score_segments(mx, w, segments, sum(map(len, rows)), sum(sizes), forward, per_segment=losses)
    require(all(rows) and len(rows) == len(sizes), "Unmatched evaluation documents")
    starts = np.cumsum([0] + [(len(row) + CONTEXT - 1) // CONTEXT for row in rows[:-1]])
    nll = np.add.reduceat(losses, starts)
    require(math.isclose(float(nll.sum()), result["val_nll_nats"], rel_tol=1e-12), "Mismatched document NLL")
    result.update(nll=nll.tolist(), bytes=sizes, probe_error=error, **activity)
    result["long"] = long_scores(mx, w, forward, *long)
    result["long"]["probe_error"] = long_error
    if reserved is not None:
        result["reserved"] = long_scores(mx, w, forward, *reserved)
        require(result["reserved"]["labels_sha256"] == RESERVED_SUFFIX, "Different reserved suffixes")
    return result


def train_one(binary, work, tokenizer, source, seed, options):
    steps = source.count(b"\n") // BATCH
    settings = b3.SETTINGS["b3"]
    # Raise the serving limit only. Training still predicts 512 positions per document.
    model = settings["config"] | options | {"max_position_embeddings": max(CONTEXTS) + 1}
    work.mkdir()
    artifact, report = base.train(binary, work, source, tokenizer=(b3.VOCAB, tokenizer),
                                  model_options=model, seed=seed, schedule_steps=steps, save_every=steps,
                                  learning_rate=settings["learning_rate"], min_lr=settings["min_lr"])
    trace = bpe.metrics(work)
    plan = json.loads((artifact.parent / "plan.json").read_bytes())["config"]
    cfg = json.loads((artifact.parent / "decoder/config.json").read_bytes())
    expected = dict(seed=seed, batch_size=BATCH, schedule="wsd", warmup_steps=64, schedule_steps=steps,
                    iters=steps, max_length=CONTEXT + 1, accumulation=1, device="metal", clip=1, decay=0.01,
                    learning_rate=float(settings["learning_rate"]), min_lr=float(settings["min_lr"]))
    require(all(plan[k] == v for k, v in expected.items()) and all(cfg[k] == v for k, v in model.items()),
            "Unexpected training configuration")
    require(report["parameters"] == 34_097_664 and report["submissions_range"] == [1, 1]
            and all(m["eval_tokens"] == 0 and not m.get("health") for m in trace), "Invalid training trace")
    require(sha((artifact / "tokenizer.json").read_bytes()) == b3.BPE_SHA256, "Export tokenizer changed")
    report.update(seed=seed, steps=steps, config=model, windows_sha256=sha(source),
                  weights_sha256=sha((artifact / "model.safetensors").read_bytes()),
                  config_sha256=sha((artifact / "config.json").read_bytes()),
                  metrics_sha256=sha((artifact.parent / "metrics.jsonl").read_bytes()))
    bpe.save(work / "training.json", report)
    return report


def paired_delta(control, candidate, sizes):
    """Paired document bootstrap for text sampling uncertainty at a fixed training seed."""
    a, b, sizes = map(np.asarray, (control, candidate, sizes))
    require(a.shape == b.shape == sizes.shape and len(sizes) and (sizes > 0).all(), "Unmatched document losses")
    delta = (b - a) / math.log(2)
    require(np.isfinite(delta).all(), "Nonfinite document losses")
    draws = np.random.default_rng(SEED).integers(len(delta), size=(10000, len(delta)))
    slopes = delta[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta_bpb=delta.sum() / sizes.sum(), ci95=np.quantile(slopes, [0.025, 0.975]).tolist())


def compare(a, b):
    require(a["bytes"] == b["bytes"] and a["token_ids_sha256"] == b["token_ids_sha256"], "Different labels")
    result = dict(short=paired_delta(a["nll"], b["nll"], a["bytes"]))
    for key in ("long", "reserved"):
        if key in a or key in b:
            x, y = a[key], b[key]
            require(x["bytes"] == y["bytes"] and x["labels_sha256"] == y["labels_sha256"], "Different suffixes")
            result[key] = {ctx: paired_delta(x["scores"][ctx]["nll"], record["nll"], x["bytes"])
                           for ctx, record in y["scores"].items()}
    return result


def train_trials(binary, directory, tokenizer, source, seeds, arms, repeats):
    """Alternate arm order and replay the trajectory before opening the scoring data."""
    jobs, timings, traces = {}, {}, {}
    for trial in range(repeats):
        for seed in (seeds if trial % 2 == 0 else reversed(seeds)):
            for name in (arms if (seed == SEED) == (trial % 2 == 0) else reversed(arms)):
                key = f"{seed}-{name}"
                path = directory / (key if trial == 0 else f"{key}-repeat{trial}")
                report = train_one(binary, path, tokenizer, source, seed, arms[name])
                trajectory = [(m["loss"], m["grad_norm"], m["tokens"], m["lr"]) for m in bpe.metrics(path)]
                if trial == 0:
                    jobs[directory / key] = report
                    traces[key] = trajectory
                else:
                    ref = jobs[directory / key]
                    require(report["weights_sha256"] == ref["weights_sha256"] and
                            report["config_sha256"] == ref["config_sha256"] and trajectory == traces[key],
                            f"Replay diverged for {key}")
                timings.setdefault(key, []).append(report["wall_s"])
                print(path.name, report["wall_s"], report["weights_sha256"], flush=True)
    bpe.save(directory / "times.json", timings)
    return jobs


def run(stage, muoneq=False):
    import mlx.core as mx

    confirm = stage == "confirm"
    binary = Path(os.environ.get("TEMPER", ROOT / ".build/temper-aot")).resolve()
    directory = ROOT / ".build/river-1" / (f"muoneq-{stage}" if muoneq else stage)
    directory.mkdir(mode=0o700, parents=True)
    tokenizer, source, keys = training_set(binary, directory)
    if stage == "screen":
        source = b"".join(source.splitlines(keepends=True)[:(STEPS // 2) * BATCH])
    require(sha(source) == (SCREEN if stage == "screen" else b3.WINDOWS_SHA), "Different training snapshot")
    tok = Tokenizer.from_file(str(tokenizer))
    bos = tok.token_to_id(bpe.SPECIALS[0])
    sample = [bpe.ids_for(tok, json.loads(row)["text"]) for row in source.splitlines()[:32]]
    seeds = (SEED, 1337) if confirm else (SEED,)
    arms = {"b3": {}, "river": WINNER}
    if stage == "screen":
        arms = {"b3": {}, "head3": {"head_polar_steps": 3}, "head6": {"head_polar_steps": 6},
                "hybrid": HYBRID, "river": WINNER}
    if muoneq:
        arms = {"river": WINNER, "muoneq": WINNER | {"muon_eq_columns": True}}
    control, candidate = ("river", "muoneq") if muoneq else ("b3", "river")
    repeats = 3 if confirm else 1
    lock = dict(seeds=seeds, arms=arms, repeats=repeats, windows_sha256=sha(source), tokenizer_sha256=b3.BPE_SHA256,
                binary_sha256=sha(binary.read_bytes()), scripts={Path(f).name: sha(Path(f).read_bytes())
                for f in (__file__, base.__file__, b3.__file__, bpe.__file__)},
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    bpe.save(directory / "locked.json", lock)
    (directory / "locked.json").chmod(0o444)
    jobs = train_trials(binary, directory, tokenizer, source, seeds, arms, repeats)
    require(sha(binary.read_bytes()) == lock["binary_sha256"], "Executable changed")
    selection(directory, tok, keys, reserve=confirm)
    reserved = None
    if confirm:
        base.verify()
        short = long = DATA / "val.jsonl"
        reserved = suffixes(tok, bpe.corpus_ids(binary, tokenizer, directory / "reserved.jsonl")[0])
    else:
        short, long = directory / "selection.jsonl", directory / "long.jsonl"
    rows, counts = bpe.corpus_ids(binary, tokenizer, short, 961928 if confirm else 692226)
    require(counts["tokens"] == (218130 if confirm else 156291), "Token count changed")
    sizes = [len(json.loads(row)["text"].encode()) for row in short.read_bytes().splitlines()]
    targets = suffixes(tok, rows if confirm else bpe.corpus_ids(binary, tokenizer, long)[0])
    scores = {}
    for work, train in jobs.items():
        score = evaluate(mx, binary, work, train, rows, sizes, bos, sample, targets, reserved)
        require(confirm or score["long"]["labels_sha256"] == SUFFIX, "Different suffixes")
        score.update(dataset_sha256=sha(short.read_bytes()), token_ids_sha256=counts["token_ids_sha256"])
        scores[work.name] = score
        bpe.save(work / "score.json", score)
        print(work.name, score["bpb"], [s["bpb"] for s in score["long"]["scores"].values()], flush=True)
    for seed in seeds:
        deltas = {arm: compare(scores[f"{seed}-{control}"], scores[f"{seed}-{arm}"]) for arm in arms if arm != control}
        bpe.save(directory / f"{seed}-deltas.json", deltas)
        print(seed, deltas[candidate]["short"], flush=True)
    require(sha(binary.read_bytes()) == lock["binary_sha256"], "Executable changed during scoring")
    require(sha(short.read_bytes()) == (HASHES["val"] if confirm else SELECTION), "Scoring shard changed")


if __name__ == "__main__":
    require(len(sys.argv) >= 2 and sys.argv[1] in ("screen", "full", "confirm")
            and sys.argv[2:] in ([], ["--muoneq"]), "Use screen, full or confirm with optional --muoneq")
    run(sys.argv[1], muoneq=bool(sys.argv[2:]))
