#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["pyarrow==27.0.0", "numpy==2.6.0", "mlx==0.33.0", "tokenizers==0.23.3"]
# ///
"""Pinned FineWeb-Edu LM benchmark. Run prepare once, then b0, b1, b2 or b3."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FINEWEB_DIR", Path.home() / "datasets/nanogpt-fineweb"))
OUT = ROOT / ".build/wave4a"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
URL = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{REV}/sample/10BT/000_00000.parquet"
SIZE = 2_152_819_114
PARTS = [
    ("prefix", 0, 48 << 20, "b96a8be9030d210d1f95ab9414452f3d2e299b7cd4f4bff1cfb6d8a6f1e5b5d3"),
    ("tail", SIZE - (4 << 20), SIZE, "90388974d0dedc877d7aa6bfebeb6883f5093008e01421d9546300ed0bfa1d35"),
]
HASHES = {
    "train": "9a2b9869b565fc5beb132e0479e2b30d6ea993797476c38ebaa26fe003c6beb4",
    "val": "ea12ba760ec85c00899c27f0532f1117cead9e2b6f438fb7f46b59a1be676f34",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows():
    """Only download Parquet ranges covering the first 16 row groups and metadata."""
    import pyarrow.parquet as pq

    cache = DATA / "source"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=cache) as sparse:
        for name, start, end, digest in PARTS:
            path = cache / name
            if not path.exists():
                raw = subprocess.check_output(["curl", "-fsSL", "--retry", "4", "-r",
                                               f"{start}-{end - 1}", URL])
                require(sha(raw) == digest, f"Unexpected {name} download")
                with path.open("xb") as f:
                    f.write(raw)
            raw = path.read_bytes()
            require(len(raw) == end - start and sha(raw) == digest, f"Bad {name} cache")
            sparse.seek(start)
            sparse.write(raw)
        sparse.seek(0)
        file = pq.ParquetFile(sparse)
        for group in range(16):
            yield from file.read_row_group(group, columns=["id", "url", "text"]).to_pylist()


def text_line(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def exact_size(records, size):
    """Take a prefix, completing it with two whole records to hit the file byte budget."""
    out, lengths = bytearray(), {}
    for raw in records:
        if len(out) + len(raw) <= size - 10_000:
            out.extend(raw)
            lengths.clear()
            continue
        need = size - len(out) - len(raw)
        if need in lengths:
            return bytes(out) + lengths[need] + raw
        lengths.setdefault(len(raw), raw)
    raise ValueError("Insufficient whole documents for this byte budget")


def disjoint(records):
    seen = (set(), set(), set())
    for i, row in enumerate(records):
        require(set(row) == {"id", "url", "text"} and all(row.values()), "Missing document metadata")
        keys = (row["id"], row["url"], sha(row["text"].encode()))
        if any(key in index for key, index in zip(keys, seen)):
            continue
        for key, index in zip(keys, seen):
            index.add(key)
        yield i, row


def prepare():
    if not all((DATA / f"{name}.jsonl").exists() for name in ("train", "val")):
        pools = {"train": [], "val": []}
        for i, row in disjoint(rows()):
            pools["val" if i < 1000 else "train"].append(text_line(row))
        for name, size in (("train", 40_000_000), ("val", 1_000_000)):
            data = exact_size(pools[name], size)
            dest = DATA / f"{name}.jsonl"
            require(sha(data) == HASHES[name], "Shard reconstruction mismatch")
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(data)
                dest.chmod(0o444)
    print(json.dumps(verify(), indent=2))


def verify():
    stats, documents = {}, []
    for name in ("train", "val"):
        path = DATA / f"{name}.jsonl"
        raw = path.read_bytes()
        digest = sha(raw)
        require(digest == HASHES[name], f"Invalid {name} checksum")
        require(path.stat().st_mode & 0o222 == 0, f"{name} must be read-only")
        parsed = [json.loads(line) for line in raw.splitlines()]
        documents.extend(parsed)
        stats[name] = dict(sha256=digest, file_bytes=len(raw), documents=len(parsed),
                           utf8_bytes=sum(len(row["text"].encode()) for row in parsed))
    require(sum(1 for _ in disjoint(documents)) == len(documents), "Repeated ID, URL or text")
    return stats


SEED, STEPS, BATCH, CONTEXT = 42, 1024, 2, 512
MODEL = dict(model_type="transformer", hidden_size=512, intermediate_size=1408,
             num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=4,
             head_dim=128, max_position_embeddings=CONTEXT + 1, tie_word_embeddings=False,
             vocab_size=259, rope_theta=1_000_000, rms_norm_eps=1e-6)


def windows():
    """Distinct training documents, one deterministic UTF-8 aligned window per ID."""
    ranked = {}
    for line in (DATA / "train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        key = sha(f"{SEED}/{row['id']}".encode())
        text = row["text"].encode()
        count = len(text) - CONTEXT + 1
        if count <= 0:
            continue
        for delta in range(min(count, 64)):
            start = (int(key, 16) + delta) % count
            try:
                sample = text[start:start + CONTEXT].decode()
            except UnicodeDecodeError:
                continue
            if sample.strip():
                ranked[key] = text_line({"text": sample})
                break
    require(len(ranked) >= STEPS * BATCH, "Insufficient distinct training windows")
    return b"".join(ranked[key] for key in sorted(ranked)[:STEPS * BATCH])


def train(binary, directory, source, *, tokenizer=None, lengths=None, save_every=STEPS,
          model_options=None, learning_rate="0.0005", min_lr="0.00005",
          seed=SEED, schedule_steps=STEPS):
    import ctypes

    # Darwin rusage_info_v4 has a UUID followed by uint64 fields. Read the
    # detached training worker's lifetime physical high water, including Metal.
    usage = ctypes.CDLL(None).proc_pid_rusage
    info = (ctypes.c_uint64 * 64)()
    config = directory / "model"
    config.mkdir()
    model = MODEL.copy()
    if model_options:
        model.update(model_options)
    if tokenizer is not None:
        vocab, path = tokenizer
        model["vocab_size"] = vocab
        (config / "tokenizer.json").write_bytes(path.read_bytes())
    if lengths is None:
        lengths = [CONTEXT] * (schedule_steps * BATCH)
    require(len(lengths) == source.count(b"\n") > 0 and len(lengths) % BATCH == 0
            and BATCH == 2 and all(0 < n <= CONTEXT for n in lengths),
            "Expected complete pairs of bounded examples")
    steps = len(lengths) // BATCH
    (config / "config.json").write_text(json.dumps(model))
    corpus = directory / "windows.jsonl"
    corpus.write_bytes(source)
    home = directory / "home"
    args = [binary, "train", corpus, "--model", config, "--device", "metal", "--name", "fineweb",
            "--recipe", "pretrain", "--batch-size", str(BATCH), "--iters", str(steps),
            "--max-length", str(CONTEXT + 1), "--accumulation", "1", "--seed", str(seed),
            "--schedule", "wsd", "--warmup-steps", "64", "--learning-rate", learning_rate,
            "--min-lr", min_lr, "--weight-decay", "0.01", "--max-grad-norm", "1",
            "--save-every", str(save_every), "--timeout", "21600", "--json"]
    if steps != schedule_steps:
        args += ["--schedule-steps", str(schedule_steps)]
    result = directory / "run.json"
    peak = 0
    pid = None
    snapshots = {}
    next_save = save_every
    with result.open("wb") as f:
        start = time.perf_counter()
        job = subprocess.Popen(args, env=dict(os.environ, TEMPER_HOME=str(home)), stdout=f)
        while job.poll() is None:
            if pid is None:
                marker = next((home / "runs").glob("*/pid"), None)
                if marker:
                    value = marker.read_text().strip()
                    if value.isdecimal():
                        pid = int(value)
            if pid and usage(pid, 4, ctypes.byref(info)) == 0:
                peak = max(peak, info[30])
            if pid and save_every < steps and next_save <= steps:
                marker_path = marker.parent / "checkpoints" / f"step-{next_save}.json"
                if marker_path.exists():
                    snapshots[str(next_save)] = time.perf_counter() - start
                    next_save += save_every
            time.sleep(0.02)
        elapsed = time.perf_counter() - start
    require(job.returncode == 0, f"Training failed, see {result}")
    run = json.loads(result.read_bytes())["data"]
    require(run["status"] == "succeeded" and run["step"] == steps and peak > 0, "Incomplete training")
    if save_every < steps:
        require(len(snapshots) == steps // save_every, "Missing checkpoint timestamps")
    path = home / "runs" / run["id"]
    require(sha((path / "train.jsonl").read_bytes()) == sha(source), "Training snapshot changed")
    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_bytes().splitlines()]
    tokens = sum(lengths)
    require(len(metrics) == steps and run["tokens"] == tokens and run["eval_records"] == 0,
            "Token or split mismatch")
    params = json.loads((path / "plan.json").read_bytes())["trainable"]
    peak_flops = metrics[0]["peak_tflops"]
    # Untied input/output matrices and the final norm are shared by both
    # depths. Only the repeated blocks and depth queries double.
    shared = (2 * model["vocab_size"] + 1) * model["hidden_size"]
    cut = 2 * schedule_steps // 5 if model.get("depth_stacking") else 0
    seen = positions = flops = 0
    for i, m in enumerate(metrics, 1):
        labels = sum(lengths[(i - 1) * BATCH:i * BATCH])
        # A packed pair includes one masked boundary. For each document
        # the first piece is context and EOS is the final label.
        used = labels + int(labels + BATCH <= CONTEXT + 1)
        seen += labels
        positions += used
        active = shared + (params - shared) // 2 if i <= cut else params
        flops += m["model_flops"]
        require(m["step"] == m["optimizer_step"] == i and m["tokens"] == seen
                and m["model_flops"] == 6 * active * used and m["step_ms"] > 0
                and m["metal_submissions"] > 0 and math.isfinite(m["loss"]) and 0 < m["grad_norm"] < math.inf
                and m["peak_tflops"] == peak_flops > 0, "Invalid step counters")
    seconds = sum(m["step_ms"] for m in metrics) / 1000
    subs = [m["metal_submissions"] for m in metrics]
    return path / "artifact", dict(
        parameters=params, tokens=tokens, train_loss=[metrics[0]["loss"], metrics[-1]["loss"]],
        step_s=seconds / steps, wall_s=elapsed, tok_s=tokens / seconds, wall_tok_s=tokens / elapsed,
        peak_mib=peak / 2**20, peak_fp32_tflops=peak_flops,
        positions=positions, checkpoint_wall_s=snapshots,
        mfu_pct=flops * 100 / (seconds * peak_flops * 1e12),
        gpu_ms_step=sum(m["metal_gpu_ms"] for m in metrics) / steps,
        submissions_step=sum(subs) / steps, submissions_range=[min(subs), max(subs)],
        upload_step=sum(m["metal_upload"] for m in metrics) / steps,
        readback_step=sum(m["metal_readback"] for m in metrics) / steps)


def logits(mx, weights, ids, *, block_attnres=False, layers=MODEL["num_hidden_layers"],
           hybrid_window=0, activity=None):
    """Independent FP32 scorer for the benchmark decoder."""
    def norm(x, name):
        return mx.fast.rms_norm(x, weights[name + ".weight"], 1e-6)

    batch, n = ids.shape
    x = weights["embed_tokens.weight"][ids]
    blocks = [x]

    def residual(step, hidden, update):
        if not block_attnres:
            return hidden + update
        if step % 4 == 1:
            blocks.append(update)
        else:
            blocks[-1] = blocks[-1] + update
        values = mx.stack(blocks)
        keys = mx.fast.rms_norm(values, None, 1e-6)
        scores = mx.sum(keys * weights[f"residual.{step}.weight"], axis=-1)
        return mx.sum(mx.softmax(scores, axis=0)[..., None] * values, axis=0)

    for layer in range(layers):
        prefix = f"layers.{layer}."
        local = hybrid_window and (layer + 1) % 4 and layer + 1 != layers

        def project(name, y):
            return y @ weights[prefix + name + ".weight"].T

        def qkv(key):
            out = project(f"self_attn.{key}_proj", u).reshape(batch, n, 4, 128)
            if key != "v":
                out = norm(out, prefix + f"self_attn.{key}_norm")
            out = out.transpose(0, 2, 1, 3)
            if key == "v":
                return out
            return mx.fast.rope(out, 128, traditional=False, base=1e6, scale=1.0, offset=0)

        u = norm(x, prefix + "input_layernorm")
        mask = "causal"
        if local and n > hybrid_window:
            pos = mx.arange(n)
            mask = (pos[:, None] >= pos) & (pos[:, None] - pos < hybrid_window)
        attn = mx.fast.scaled_dot_product_attention(
            qkv("q"), qkv("k"), qkv("v"), scale=128**-0.5, mask=mask)
        out = project("self_attn.o_proj", attn.transpose(0, 2, 1, 3).reshape(batch, n, 512))
        x = residual(2 * layer + 1, x, out)
        v = norm(x, prefix + "post_attention_layernorm")
        gate = project("mlp.gate_proj", v)
        product = gate * mx.sigmoid(gate) * project("mlp.up_proj", v)
        if activity is not None:
            activity.append(mx.mean(mx.abs(product), axis=(0, 1)))
        down = project("mlp.down_proj", product)
        x = residual(2 * layer + 2, x, down)
    return norm(x, "norm") @ weights["lm_head.weight"].T


def probe_logits(mx, weights, artifact, binary, ids, forward=logits):
    import numpy as np

    require(all(w.dtype == mx.float32 for w in weights.values()), "Expected FP32 master weights")
    scores = np.asarray(forward(mx, weights, mx.array([ids]))[0, -1])
    raw = subprocess.check_output([binary, "infer", artifact, "--device", "cpu", "--token-ids",
                                   ",".join(map(str, ids)), "--top-logits", "5", "--max-tokens", "1",
                                   "--temperature", "0", "--json"])
    top = json.loads(raw)["data"]["predictions"]
    error = max(abs(float(scores[t["id"]]) - t["logit"]) for t in top)
    require(error < 0.001 and int(scores.argmax()) == top[0]["id"], "Scorer parity failed")
    return error


def score_segments(mx, weights, segments, expected_tokens, expected_bytes, forward=logits, *, per_segment=None):
    """Each label contributes once. Drop padding, context and EOS before summing."""
    import numpy as np

    nll, count = 0.0, 0
    for i in range(0, len(segments), 16):
        batch = segments[i:i + 16]
        buf = np.zeros((len(batch), CONTEXT + 1), dtype=np.int32)
        for row, tokens in enumerate(batch):
            buf[row, :len(tokens)] = tokens
        scores = forward(mx, weights, mx.array(buf[:, :-1]))
        target = mx.take_along_axis(scores, mx.array(buf[:, 1:, None]), axis=-1)[..., 0]
        losses = np.asarray(mx.logsumexp(scores, axis=-1) - target)
        for loss, tokens in zip(losses, batch):
            count += len(tokens) - 1
            value = float(loss[:len(tokens) - 1].sum(dtype=np.float64))
            nll += value
            if per_segment is not None:
                per_segment.append(value)
    require(count == expected_tokens and math.isfinite(nll), "Incomplete validation")
    return dict(val_nll_nats=nll, val_tokens=count, val_utf8_bytes=expected_bytes,
                bpb=nll / (expected_bytes * math.log(2)))


def evaluate(artifact, binary, probe, expected_bytes):
    import mlx.core as mx

    weights = mx.load(str(artifact / "model.safetensors"))
    error = probe_logits(mx, weights, artifact, binary, list(probe.encode()[:57]))
    start = time.perf_counter()
    segments = []
    for line in (DATA / "val.jsonl").read_bytes().splitlines():
        text = json.loads(line)["text"].encode()
        for i in range(0, len(text), CONTEXT):
            segments.append([256 if i == 0 else text[i - 1], *text[i:i + CONTEXT]])
    held = score_segments(mx, weights, segments, expected_bytes, expected_bytes)
    return dict(**held, eval_s=time.perf_counter() - start, probe_max_logit_error=error)


def bench(name):
    stats = verify()
    source = windows()
    binary = Path(os.environ.get("TEMPER", ROOT / ".build/temper-aot")).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = OUT / f"{name}.json"
    require(not receipt.exists(), "A receipt already exists for this run")
    directory = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=OUT))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain", "--", "src", "pkg"], cwd=ROOT),
            "Commit source changes before benchmarking")
    print(f"{name} {revision} {directory.name}", flush=True)
    artifact, measured = train(binary, directory, source)
    probe = json.loads(source.splitlines()[0])["text"]
    held = evaluate(artifact, binary, probe, stats["val"]["utf8_bytes"])
    require(stats == verify(), "Corpus changed during measurement")
    record = dict(label=name, revision=revision, dataset=stats, windows_sha256=sha(source),
                  binary_sha256=sha(binary.read_bytes()), harness_sha256=sha(Path(__file__).read_bytes()),
                  weights_sha256=sha((artifact / "model.safetensors").read_bytes()),
                  config=MODEL, seed=SEED, steps=STEPS, batch=BATCH, context=CONTEXT,
                  **measured, **held)
    with receipt.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    require(len(sys.argv) == 2 and sys.argv[1] in ("prepare", "b0", "b1", "b2", "b3"),
            "Usage: uv run scripts/bench_nanogpt.py prepare|b0|b1|b2|b3")
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "b3":
        from bench_frontier import run
        run()
    elif sys.argv[1] == "b2":
        from bench_superbpe import run
        run()
    else:
        bench(sys.argv[1])
