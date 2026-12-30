#!/usr/bin/env python3
"""Measure isolated question branches on a local frozen Qwen3.5 text checkpoint."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build/decision-metal"
URL = "https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews"
CSV_SHA = "bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0"
DEPARTMENTS = ["Tops", "Dresses", "Bottoms", "Intimate", "Jackets", "Trend"]
TASKS = ["choice", "binary", "ordered"]
QUESTIONS = [
    "Which department sells this item? Choose A for tops, B for dresses, C for bottoms, "
    "D for intimates, E for jackets or F for trend pieces. Reply with just the letter.",
    "Would the reviewer recommend this item? Answer only No or Yes.",
    "How many stars did the reviewer give this product on a scale from 1 (worst) to 5 (best)? "
    "Reply with a single digit.",
]
OPTIONS = [list("ABCDEF"), ["No", "Yes"], list("12345")]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reviews(archive, counts):
    with zipfile.ZipFile(archive) as source:
        info = source.getinfo("Womens Clothing E-Commerce Reviews.csv")
        if info.file_size != 8483448:
            raise ValueError("Unexpected review corpus size")
        raw = source.read(info)
    if hashlib.sha256(raw).hexdigest() != CSV_SHA:
        raise ValueError("The pinned review corpus changed")
    groups = [[], []]
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        product, text = row["Clothing ID"], row["Review Text"].strip()
        key = sha(" ".join(text.casefold().split()))
        if not text or not product or row["Department Name"] not in DEPARTMENTS or key in seen:
            continue
        seen.add(key)
        labels = [DEPARTMENTS.index(row["Department Name"]),
                  int(row["Recommended IND"]), int(row["Rating"]) - 1]
        split = int(sha("decision/product/" + product)[:2], 16) % 4 != 0
        groups[split].append((key, product, dict(text=text, labels=labels)))
    selected = [sorted(group)[:n] for group, n in zip(groups, counts, strict=True)]
    products = [{item[1] for item in group} for group in selected]
    if products[0] & products[1] or tuple(map(len, selected)) != counts:
        raise ValueError("Invalid product split")
    return [item[2] for group in selected for item in group], list(map(len, products))


def execute(model, work, cfg):
    (work / "settings.json").write_text(json.dumps(dict(model=str(model.resolve()), **cfg),
                                                   ensure_ascii=False))
    env = dict(os.environ, TEMPER_HOME=str(work / "home"), BLOOD_NO_VERDICT_CACHE="1",
               TMPDIR=str(work), TEMPER_DECISION_BENCH=str(work))
    subprocess.run(["blood", "--db", ".blood/build", "--frozen", "test", "--engine", "native",
                    "--release", "-k", "pretrained decision real held-out", "--timeout", "3600",
                    "--show-output"], env=env, cwd=ROOT, check=True)
    return json.loads((work / "run.json").read_text())


def verify(labels, logits, report):
    # Recompute the rates independently of the native metric implementation.
    brier = nll = hits = 0
    bins = [0.0] * 15
    for y, z in zip(labels, logits, strict=True):
        weights = [math.exp((x - max(z)) / report["temperature"]) for x in z]
        probs = [x / sum(weights) for x in weights]
        hit = probs.index(max(probs)) == y
        hits += hit
        brier += sum((p - (i == y)) ** 2 for i, p in enumerate(probs))
        nll -= math.log(probs[y])
        bins[min(14, int(15 * max(probs)))] += max(probs) - hit
    for name, value in (("brier", brier), ("nll", nll), ("ece", sum(map(abs, bins)))):
        if not math.isclose(value / len(labels), report[name], abs_tol=1e-10):
            raise ValueError(f"{name} mismatch")
    return hits


def summarize(run, cfg, products):
    start = cfg["split"]
    rows = cfg["reviews"][start:]
    raw = run.pop("logits")
    summary = dict(csv_sha256=CSV_SHA, calibration=start, held_out=len(rows), products=products,
                   prefix_tokens=statistics.median(run["prefix"]), branches=run["branches"],
                   trials=cfg["paired"], max_logit_delta=run["max_delta"],
                   max_probability_delta=run["max_prob_delta"], isolation=run["isolation"],
                   decoder_delta=run["decoder_delta"], decoder_prob_delta=run["decoder_prob_delta"])
    for col, task in enumerate(TASKS):
        logits = [row[col] for row in raw[start:]]
        labels = [r["labels"][col] for r in rows]
        metrics = {}
        for tag in ("before", "after"):
            values = run[tag][col]
            hits = verify(labels, logits, values)
            metrics[tag] = {k: values[k] for k in ("temperature", "brier", "ece", "nll")}
        summary[task] = dict(correct=hits, **metrics)
    for name in ("shared", "solo"):
        samples = run[name]
        if len(samples) != cfg["paired"]:
            raise ValueError("Missing paired timings")
        summary[name] = {key: statistics.median(t[key] for t in samples)
                         for key in ("wall_ms", "gpu_ms", "submissions", "scratch_bytes")}
    summary["speedup"] = summary["solo"]["wall_ms"] / summary["shared"]["wall_ms"]
    summary["paired_prefix"] = run["prefix"][1:1 + cfg["paired"]]
    summary["measurements"] = [run["shared"], run["solo"]]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        work = Path(directory)
        archive = args.archive or work / "reviews.zip"
        if not args.archive:
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                            "--max-time", "120", URL, "-o", archive], check=True)
        data, products = reviews(archive, (256, 512))
        cfg = dict(reviews=data, split=256, questions=QUESTIONS, options=OPTIONS, paired=24)
        run = execute(args.model, work, cfg)
        summary = summarize(run, cfg, products)
        for filename in ("model.safetensors", "config.json", "tokenizer.json"):
            with (args.model / filename).open("rb") as file:
                summary[filename] = hashlib.file_digest(file, "sha256").hexdigest()
    receipt = json.dumps(summary, indent=2, allow_nan=False)
    (OUT / "receipt.json").write_text(receipt + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
