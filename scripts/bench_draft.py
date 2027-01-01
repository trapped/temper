#!/usr/bin/env python3
"""Alternate generation order and require exact greedy parity on every run."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


def summarize(seconds):
    return dict(median=statistics.median(seconds), minimum=min(seconds), maximum=max(seconds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--temper", default=".build/temper")
    parser.add_argument("--lookahead", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2:
        parser.error("Use an even number of rounds, at least four")
    command = [args.temper, "draft", "eval", str(args.draft), "--target", args.target,
               "--dataset", args.dataset, "--lookahead", str(args.lookahead),
               "--max-tokens", str(args.max_tokens), "--json", "--order"]
    manifest = args.draft / "draft_manifest.json"
    frozen = manifest.read_bytes()
    target = json.loads(frozen)["spec"]["target"]["weights_sha256"]
    runs = []
    for i in range(args.rounds):
        order = "draft-first" if i % 2 == 0 else "target-first"
        r = json.loads(subprocess.check_output([*command, order]))["data"]
        if not (r["exact"] and r["matched_tokens"] == r["tokens"] > 0
                and r["token_sha256"] == r["reference_sha256"] and r["order"] == order
                and r["replays"] == 0 and r["verify_steps"] == r["target_forwards"]
                and manifest.read_bytes() == frozen):
            raise RuntimeError(f"Parity, replay or checkpoint failure in round {i + 1}")
        for key in ("device", "dataset_sha256", "max_tokens", "lookahead", "token_sha256",
                    "draft_bytes", "target_bytes", "prompts", "tokens"):
            if runs and r[key] != runs[0][key]:
                raise RuntimeError(f"{key} changed in round {i + 1}")
        runs.append(r)
    plain = summarize([r["target_only_seconds"] for r in runs])
    draft = summarize([r["speculative_seconds"] for r in runs])
    print(json.dumps(dict(target_sha256=target, manifest_sha256=hashlib.sha256(frozen).hexdigest(),
                          target_seconds=plain, speculative_seconds=draft,
                          speedup=plain["median"] / draft["median"], runs=runs), indent=2))


if __name__ == "__main__":
    main()
