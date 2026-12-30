"""Fixed-budget B2/B3 replays for bench_nanogpt.py. Fit nothing during evaluation."""
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import time

from tokenizers import Tokenizer
import bench_nanogpt as base
import bench_superbpe as bpe
from bench_nanogpt import BATCH, CONTEXT, DATA, HASHES, OUT, ROOT, SEED, STEPS, require, sha

VOCAB = 8192
PRIOR = OUT / "b2" / str(VOCAB)
TOKENIZER = PRIOR / "tokenizer.json"
BPE_SHA256 = "8db188e2dbb6cf99e7394e2d47ddc1fd7ebb4b6b328c7c4dcd9b040e493178e9"
WINDOWS_SHA = "1309c9c63479119c7f3ac91242551388595f5b77553b9fb16022bf4b09ffb417"
B2_WEIGHTS = "27c0e059084e55d0531356bcebfdf8077f45ee639e208d40ac62040f5f0ba962"
STRIDE = 64
DEST = ROOT / ".build/wave5a/b3"
SETTINGS = {
    "b2": dict(config={}, learning_rate="0.0005", min_lr="0.00005"),
    "b3": dict(config={"block_attnres": True, "depth_stacking": True, "polar_express": True},
               learning_rate="0.001", min_lr="0.0001"),
}


def training_set(binary):
    """Prove document selection and IDs against the training shard alone."""
    require(sha(bpe.TRAIN.read_bytes()) == HASHES["train"] and bpe.TRAIN.stat().st_mode & 0o222 == 0,
            "Expected the original read-only training shard")
    require(sha(TOKENIZER.read_bytes()) == BPE_SHA256, "Different tokenizer")
    fit = json.loads((PRIOR / "fit.json").read_bytes())
    require(fit["train_sha256"] == HASHES["train"] and fit["tokenizer_sha256"] == BPE_SHA256,
            "Tokenizer fit provenance changed")
    path = PRIOR / "tokens/windows.jsonl"
    source = path.read_bytes()
    require(sha(source) == WINDOWS_SHA, "Different training windows")
    windows, keys = bpe.token_windows(PRIOR.parent, STEPS)
    require(source == b"".join(windows[VOCAB]) and len(set(keys)) == STEPS * BATCH,
            "Could not reproduce B2 selection")
    rows, counts = bpe.corpus_ids(binary, TOKENIZER, path, 4_691_881)
    require(all(len(row) == CONTEXT for row in rows), "Incomplete context")
    return source, counts


def train_one(binary, source, arm, curve):
    settings = SETTINGS[arm]
    name = arm + ("-curve" if curve else "")
    work = DEST / name
    work.mkdir()
    artifact, report = base.train(
        binary, work, source, tokenizer=(VOCAB, TOKENIZER),
        model_options=settings["config"], learning_rate=settings["learning_rate"],
        min_lr=settings["min_lr"], save_every=STRIDE if curve else STEPS)
    trace = bpe.metrics(work)
    plan = json.loads((artifact.parent / "plan.json").read_bytes())
    config = json.loads((artifact.parent / "decoder/config.json").read_bytes())
    expected_plan = dict(device="metal", schedule="wsd", warmup_steps=64, schedule_steps=STEPS,
                         batch_size=BATCH, accumulation=1, seed=SEED, max_length=CONTEXT + 1,
                         learning_rate=float(settings["learning_rate"]), min_lr=float(settings["min_lr"]))
    require(all(plan["config"][k] == v for k, v in expected_plan.items())
            and all(config[k] == v for k, v in settings["config"].items()), "Training settings changed")
    require(all(m["eval_tokens"] == 0 and m["metal_submissions"] == 1 for m in trace),
            "Expected exactly one submission and no evaluation in training")
    require((artifact / "tokenizer.json").read_bytes() == TOKENIZER.read_bytes(), "Tokenizer changed")
    expected = 34_089_472 + 8_192 * settings["config"].get("block_attnres", False)
    require(report["parameters"] == expected, "Different parameter count")
    weights = sha((artifact / "model.safetensors").read_bytes())
    if arm == "b2":
        require(weights == B2_WEIGHTS, "B2 did not reproduce bit for bit")
    if curve:
        timed = bpe.metrics(DEST / arm)
        primary = json.loads((DEST / arm / "training.json").read_bytes())
        fields = ("step", "optimizer_step", "tokens", "lr", "model_flops", "loss", "grad_norm")
        require(weights == primary["weights_sha256"] and all(
            m[key] == r[key] for m, r in zip(trace, timed, strict=True) for key in fields),
            "Checkpoint replay changed the measured trajectory")
    report.update(weights_sha256=weights, windows_sha256=sha(source), arm=arm,
                  model_flops=sum(m["model_flops"] for m in trace),
                  metric_sha256=sha((artifact.parent / "metrics.jsonl").read_bytes()),
                  tokenizer_sha256=BPE_SHA256, utf8_bytes=4_691_881,
                  settings=settings, steps=STEPS, seed=SEED)
    bpe.save(work / "training.json", report)
    print(f"{name} {report['wall_s']:.6f}s, {weights}", flush=True)
    return report


def score_one(mx, binary, arm, batches, probe, sizes, token_hash):
    work = DEST / arm
    artifact = bpe.artifact_for(work)
    curve = DEST / (arm + "-curve")
    checkpoints = bpe.artifact_for(curve).parent / "checkpoints"
    trace = bpe.metrics(curve)
    report = json.loads((work / "training.json").read_bytes())
    times = json.loads((curve / "training.json").read_bytes())["checkpoint_wall_s"]
    file = artifact / "model.safetensors"
    require(sha(file.read_bytes()) == report["weights_sha256"], "Export changed")
    weights = mx.load(str(file))
    require(all(a.dtype == mx.float32 for a in weights.values())
            and sum(x.size for x in weights.values()) == report["parameters"], "Invalid export")
    config = json.loads((artifact / "config.json").read_bytes())
    depth = report["settings"]["config"].get("block_attnres", False)
    require(config["vocab_size"] == VOCAB and config["num_hidden_layers"] == 8
            and config.get("block_attnres", False) == depth
            and not config.get("depth_stacking") and not config.get("polar_express"),
            "Unexpected decoder settings in export")
    forward = partial(base.logits, block_attnres=depth)
    error = base.probe_logits(mx, weights, artifact, binary, probe, forward)
    start = time.perf_counter()
    held = base.score_segments(mx, weights, *batches, forward)
    held["eval_s"] = time.perf_counter() - start
    check = bpe.temper(binary, "tokenize", "eval", TOKENIZER, DATA / "val.jsonl",
                       "--nll-nats", str(held["val_nll_nats"]))
    require(check["token_ids_sha256"] == token_hash and abs(check["bpb"] - held["bpb"]) < 1e-12,
            "BPB or validation IDs changed")
    points = []
    for step in range(STRIDE, STEPS + 1, STRIDE):
        path = checkpoints / f"step-{step}.safetensors"
        info = json.loads(path.with_suffix(".json").read_bytes())
        require(info["step"] == step and info["tokens"] == trace[step - 1]["tokens"]
                and info["sha256"] == sha(path.read_bytes()), "Invalid checkpoint")
        state = mx.load(str(path))
        snapshot = {name: state[name] for name in weights}
        require(all(x.shape == weights[k].shape and x.dtype == mx.float32 for k, x in snapshot.items()),
                "Unexpected checkpoint tensors")
        if step == STEPS:
            require(all(mx.array_equal(snapshot[k], v).item() for k, v in weights.items()),
                    "Final checkpoint differs from published model")
        grow = report["settings"]["config"].get("depth_stacking", False)
        layers = 4 if grow and step <= 2 * STEPS // 5 else 8
        point = base.score_segments(mx, snapshot, *batches, partial(forward, layers=layers))
        point["layers"] = layers
        point.update(step=step, tokens=info["tokens"], utf8_bytes=sum(sizes[:step * BATCH]),
                     model_flops=sum(m["model_flops"] for m in trace[:step]),
                     optimizer_s=sum(m["step_ms"] for m in trace[:step]) / 1000,
                     wall_s=times[str(step)], sha256=info["sha256"])
        points.append(point)
        print(f"{arm} {step}: {point['bpb']:.9f} BPB, {point['wall_s']:.6f}s", flush=True)
        del snapshot, state
    require(abs(held["bpb"] - points[-1]["bpb"]) < 1e-7, "Replay score mismatch")
    return dict(**report, **held, probe_max_logit_error=error, checkpoints=points)


def evaluate(binary, source):
    import mlx.core as mx

    stats = base.verify()
    require(stats["val"]["utf8_bytes"] == 961_928, "Wrong validation corpus")
    rows, counts = bpe.corpus_ids(binary, TOKENIZER, DATA / "val.jsonl", 961_928)
    require(counts["tokens"] == 218_130, "Held-out token count changed")
    tok = Tokenizer.from_file(str(TOKENIZER))
    bos = tok.token_to_id(bpe.SPECIALS[0])
    segments = [[bos if i == 0 else ids[i - 1], *ids[i:i + CONTEXT]]
                for ids in rows for i in range(0, len(ids), CONTEXT)]
    batches = segments, counts["tokens"], counts["utf8_bytes"]
    texts = [json.loads(r)["text"] for r in source.splitlines()]
    probe = bpe.ids_for(tok, texts[0])[:57]
    sizes = [len(t.encode()) for t in texts]
    results = {arm: score_one(mx, binary, arm, batches, probe, sizes, counts["token_ids_sha256"])
               for arm in SETTINGS}
    prior = json.loads((OUT / "b2.json").read_bytes())
    require(prior["dataset"] == stats and prior["results"][str(VOCAB)]["tokens"]["weights_sha256"]
            == B2_WEIGHTS, "Missing matching B2 receipt")
    targets = {"b1": prior["b1"]["bpb"], "b2": prior["results"][str(VOCAB)]["tokens"]["bpb"]}
    require(abs(results["b2"]["bpb"] - targets["b2"]) < 1e-7, "BPB failed to reproduce")
    for result in results.values():
        result["first_hits"] = {name: next((p for p in result["checkpoints"] if p["bpb"] <= target),
                                           None) for name, target in targets.items()}
    require(stats == base.verify(), "Validation shard changed")
    return dict(dataset=stats, validation=counts, targets=targets, results=results, stride=STRIDE)


def run():
    binary = Path(os.environ.get("TEMPER", ROOT / ".build/temper-aot")).resolve()
    require(not subprocess.check_output(["git", "status", "--porcelain", "--", "src", "pkg", "scripts"],
                                        cwd=ROOT), "Commit changes before benchmarking")
    source, counts = training_set(binary)
    receipt = DEST.parent / "b3.json"
    require(not receipt.exists() and not DEST.exists(), "B3 directory or receipt already exists")
    DEST.mkdir(parents=True, mode=0o700)
    locked = dict(settings=SETTINGS, stride=STRIDE, windows_sha256=sha(source),
                  tokenizer_sha256=BPE_SHA256, binary_sha256=sha(binary.read_bytes()),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  scripts={Path(path).name: sha(Path(path).read_bytes())
                           for path in (__file__, base.__file__, bpe.__file__)})
    bpe.save(DEST / "locked.json", locked)
    (DEST / "locked.json").chmod(0o444)
    # Measure once with only the final save. Replay in reverse order to
    # time the first sampled target crossings, including earlier saves.
    for name in ("b2", "b3"):
        train_one(binary, source, name, False)
    for name in ("b3", "b2"):
        train_one(binary, source, name, True)
    require(locked["binary_sha256"] == sha(binary.read_bytes()), "Binary changed during measurement")
    require(sha(TOKENIZER.read_bytes()) == BPE_SHA256, "Tokenizer changed during measurement")
    require(locked["scripts"] == {p: sha((ROOT / "scripts" / p).read_bytes()) for p in locked["scripts"]},
            "Scoring or timing code changed")
    # Verify both standalone exports reproduce exactly the same labels
    # and boundary masks. Keep this out of timed and trajectory runs.
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = [bpe.ids_for(tok, json.loads(row)["text"]) for row in source.splitlines()]
    for arm in SETTINGS:
        records = bpe.temper(binary, "datasets", "tokenize", DEST / arm / "windows.jsonl",
                             "--model", bpe.artifact_for(DEST / arm), "--recipe", "cpt",
                             "--max-length", str(CONTEXT + 1), "--limit", str(len(rows)))
        require(all(r["ids"] == ids + [VOCAB - 2] and r["mask"] == [False] + [True] * CONTEXT
                    and not r["truncated"] for r, ids in zip(records, rows, strict=True)),
                "Standalone tokenization changed")
    report = evaluate(binary, source)
    bpe.save(receipt, dict(locked=locked, train=counts, **report))
    receipt.chmod(0o444)
