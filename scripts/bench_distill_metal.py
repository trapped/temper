#!/usr/bin/env python3
"""Compare offline Metal and CPU replay using two local, tokenizer-matched exports."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build/distill-metal"


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def measure(args, work):
    env = dict(os.environ, TEMPER_HOME=str(work / "home"), BLOOD_NO_VERDICT_CACHE="1",
               TMPDIR=str(work), TEMPER_KD_BENCH=str(work))
    data = work / "data.jsonl"
    with args.train.open(encoding="utf-8") as file, data.open("w", encoding="utf-8") as dest:
        for _ in range(2):
            dest.write(json.dumps({"text": json.loads(next(file))["text"]}, ensure_ascii=False) + "\n")
    (work / "settings.json").write_text(json.dumps(dict(teacher=str(args.teacher.resolve()),
        student=str(args.student.resolve()), length=129)))
    subprocess.run(["blood", "--db", ".blood/build", "--frozen", "test", "--engine", "native",
                    "--release", "-k", "Metal cached distillation real dense teacher",
                    "--timeout", "300", "--show-output"], env=env, cwd=ROOT, check=True)
    ref = json.loads((work / "reference.json").read_text())
    report = dict(reference=ref, data_sha256=fingerprint(data), caches={})
    for name in ("teacher", "student"):
        report[name + "_sha256"] = fingerprint(getattr(args, name) / "model.safetensors")

    def cli(*opts):
        start = time.perf_counter()
        response = subprocess.run([args.binary, "distill", *opts, "--json"], cwd=ROOT, env=env,
                                  check=True, stdout=subprocess.PIPE, timeout=600)
        elapsed = time.perf_counter() - start
        return json.loads(response.stdout)["data"], elapsed

    # Timing includes the entire cache command, with the teacher process
    # gone before either replay begins. Compare identical cache bytes.
    for k in (64, ref["vocab"]):
        cache = work / f"cache{k}"
        receipt, wall = cli("cache", data, "-t", args.teacher.resolve(), "-o", cache,
                            "--max-length", "129", "--top-k", str(k))
        meta = receipt["cache"]
        if meta["tokens"] != ref["tokens"] or meta["vocab_size"] != ref["vocab"]:
            raise ValueError("Reference and cache dimensions differ")
        entry = dict(teacher_s=wall, bytes=meta["cache_bytes"], tokens=meta["tokens"])
        report["caches"][str(k)] = entry
        for device in ("cpu", "metal"):
            out = work / f"{device}{k}"
            iters = 10 if k == 64 else 1
            r, seconds = cli("train", cache, "--model", args.student.resolve(), "--device", device,
                             "--batch-size", "2", "--iters", str(iters), "--rank", "8",
                             "--learning-rate", "0.0001", "--adapter-path", out)
            steps = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
            if (r["trained_tokens"] != ref["tokens"] * iters or r["device"] != device
                or len(steps) != iters or r["final_loss"] >= r["initial_loss"]
                or any(step["tokens"] != ref["tokens"] or (step["metal_gpu_ms"] > 0) != (device == "metal")
                       for step in steps)):
                raise ValueError("Wrong student, timing, token count or loss")
            stats = entry[device] = dict(initial=r["initial_loss"], final=r["final_loss"],
                trainable=r["trainable"], layers=r["num_layers"], wall_s=seconds, steps=steps)
            if iters > 1:
                for key in ("step_ms", "metal_gpu_ms", "metal_submissions", "metal_scratch_bytes"):
                    stats["median_" + key] = statistics.median(s[key] for s in steps[1:])
        a, b = entry["cpu"], entry["metal"]
        if (a["trainable"], a["layers"]) != (b["trainable"], b["layers"]):
            raise ValueError("Mismatched parameters")
        entry["max_loss_delta"] = max(abs(x - y) for x, y in zip(
            [s["loss"] for s in a["steps"]] + [a["final"]],
            [s["loss"] for s in b["steps"]] + [b["final"]], strict=True))
        if not math.isfinite(entry["max_loss_delta"]) or entry["max_loss_delta"] > 1e-5:
            raise ValueError("CPU and Metal diverged")
        target = ref["marginal_kl"] if k == 64 else ref["full_kl"]
        entry["fp16_cache_error"] = a["initial"] - target
        if abs(entry["fp16_cache_error"]) > 0.0001:
            raise ValueError("Cache loss differs from the original dense teacher")
        if k == 64:
            report["step_speedup"] = a["median_step_ms"] / b["median_step_ms"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("--train", type=Path, default=Path.home() / "datasets/nanogpt-fineweb/train.jsonl")
    parser.add_argument("--binary", type=Path, default=ROOT / ".build/temper")
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        result = measure(parser.parse_args(), Path(directory))
    data = json.dumps(result, indent=2, allow_nan=False)
    (OUT / "receipt.json").write_text(data + "\n")
    print(data)
