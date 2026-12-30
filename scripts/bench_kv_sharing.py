#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.16.0", "safetensors==0.8.0", "tokenizers==0.23.3", "numpy==2.6.0"]
# ///
"""Independent CPU finite differences and equal-model-FLOP Metal KV ablations."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from bench_nanogpt import BATCH, CONTEXT, DATA, HASHES, MODEL, ROOT, require, sha
from bench_frontier import BPE_SHA256, PRIOR, TOKENIZER, VOCAB, WINDOWS_SHA
import bench_superbpe as bpe

ARMS = ("baseline", "cla2", "cla4", "yoco", "last1", "last2")
OUT = ROOT / ".build/kv-sharing"


def native(test, **env):
    subprocess.run(["blood", "--db", ".blood/build", "--frozen", "test", "--engine", "native",
                    "--release", "-k", test, "--show-output", "--timeout", "900"], check=True, cwd=ROOT,
                   env={**os.environ, "BLOOD_NO_VERDICT_CACHE": "1", **env})


def objective(name, weights):
    """FP64 on two separate documents. No Temper mask, route or gradient code."""
    strict = name.startswith("last")
    pos = torch.arange(16)
    distance = pos[:, None] - pos
    angles = pos[:, None] * (1e6 ** (-torch.arange(64, dtype=torch.float64) / 64))
    labels = torch.arange(2, 34)
    w = {k.removesuffix(".weight"): v for k, v in weights.items()}

    def norm(x, key):
        return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w[key]

    def project(x, key, heads):
        y = F.linear(x, w[key + "_proj"]).view(2, 16, heads, 128).transpose(1, 2)
        if key.endswith("v"):
            return y
        a, b = norm(y, key + "_norm").chunk(2, dim=-1)
        return torch.cat((a * angles.cos() - b * angles.sin(),
                          b * angles.cos() + a * angles.sin()), dim=-1)

    def decode(bank, prefix):
        x = w["embed_tokens"][labels - 1].view(2, 16, -1)
        for i in range(4):
            p = f"layers.{i}."
            a = p + "self_attn."
            z = norm(x, p + "input_layernorm")
            if prefix and i == 3:
                return project(z, a + "k", 1), project(z, a + "v", 1)
            if (name == "baseline" or (name.startswith("cla") and i % int(name[-1]) == 0)
                    or (name == "yoco" and i <= 2)):
                bank = project(z, a + "k", 1), project(z, a + "v", 1)
            q, (k, v) = project(z, a + "q", 2), bank
            mask = (distance >= int(strict)) & (distance < (5 if name == "yoco" and i < 2 else 16))
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(128)
            prob = scores.masked_fill(~mask, -1e30).softmax(-1).masked_fill(~mask, 0)
            y = (prob @ v).transpose(1, 2).flatten(2)
            x = x + F.linear(y, w[a + "o_proj"])
            z = norm(x, p + "post_attention_layernorm")
            mid = F.silu(F.linear(z, w[p + "mlp.gate_proj"])) * F.linear(z, w[p + "mlp.up_proj"])
            x = x + F.linear(mid, w[p + "mlp.down_proj"])
        return F.cross_entropy(F.linear(norm(x, "norm"), w["lm_head"]).flatten(0, 1),
                               labels, reduction="sum")

    if not strict:
        return lambda: decode(None, False)
    # Freeze the detached prefix once, including for all perturbed evaluations.
    with torch.no_grad():
        bank = (torch.zeros(2, 1, 16, 128, dtype=torch.float64),) * 2
        for _ in range(int(name[-1])):
            bank = decode(bank, True)
    return lambda: decode(decode(bank, True), False)


def differences(directory, name):
    gpu = {p: load_file(directory / f"{name}-{p}.safetensors") for p in ("float", "half")}
    params = {k: v.double().requires_grad_() for k, v in gpu["float"].items() if k.endswith(".weight")
              and not k.startswith("grad.")}
    fn = objective(name, params)
    loss = fn()
    loss.backward()
    errors = dict(cpu=0., float=0., half=0., float_l2=0., half_l2=0.)
    h = 1e-5
    with torch.no_grad():
        for key, tensor in params.items():
            ref = tensor.grad
            require(ref.norm().item() > 0, f"Disconnected {name}/{key}")
            single = torch.zeros_like(ref)
            single.flatten()[ref.abs().argmax()] = 1
            base = tensor.clone()
            for u in (ref / ref.norm(), single):
                tensor.copy_(base + h * u)
                plus = fn().item()
                tensor.copy_(base - h * u)
                minus = fn().item()
                tensor.copy_(base)
                fd = (plus - minus) / (2 * h)
                for engine in ("cpu", *gpu):
                    grad = ref if engine == "cpu" else gpu[engine]["grad." + key].double()
                    error = abs((grad * u).sum().item() / fd - 1)
                    require(math.isfinite(error), f"Invalid {engine}/{key} derivative")
                    errors[engine] = max(errors[engine], error)
            for p, values in gpu.items():
                require(torch.equal(tensor, values[key]), "Initialization changed")
                error = ((values["grad." + key].double() - ref).norm() / ref.norm()).item()
                require(math.isfinite(error), f"Invalid {p}/{key} gradient")
                errors[p + "_l2"] = max(errors[p + "_l2"], error)
        for p, values in gpu.items():
            require(abs(values["loss"].item() / loss.item() - 1) < 1e-4, f"{p} loss mismatch")
    print(name, len(params) * 2, errors, flush=True)
    require(errors["cpu"] <= 1e-5 and max(errors.values()) <= .01, "KV derivative mismatch")
    return dict(probes=len(params) * 2, **errors)


def verify():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        native("KV sharing Metal probes", TEMPER_KV_PROBES=tmp)
        return {name: differences(Path(tmp), name) for name in ARMS}


def budget(name):
    """Count contractions including CCE replay, Flash recomputation and the five Muon polar steps."""
    d, f, layers = MODEL["hidden_size"], MODEL["intermediate_size"], MODEL["num_hidden_layers"]
    tokens = BATCH * CONTEXT
    warmup = int(name[-1]) if name.startswith("last") else 0
    banks = dict(baseline=8, cla2=4, cla4=2, yoco=5, last1=1, last2=1)[name]

    def pairs(window, diagonal):
        return BATCH * sum(min(i + int(diagonal), window) for i in range(CONTEXT))

    # Two forward, three dQ and four dKV matrix products per live pair.
    shared = 2 * d * d
    local = 2 * d * d + 3 * d * f
    passes = layers if not warmup else 2 * layers - 1
    model = tokens * (6 * (passes * local + banks * shared) + 8 * VOCAB * d)
    model += 18 * d * (passes * pairs(CONTEXT, not warmup))
    if name == "yoco":
        model -= 18 * d * (layers // 2) * (pairs(CONTEXT, True) - pairs(128, True))
    if warmup:
        model += warmup * (2 * tokens * ((layers - 1) * local + shared)
                           + 4 * d * (layers - 1) * pairs(CONTEXT, False))
    # For r=min(rows, cols), c=max(rows, cols), each polar step computes
    # XX', its square and the polynomial times X. All hidden matrices use Muon.
    def polar(c):
        return 5 * (4 * d * d * c + 2 * d ** 3)
    optimizer = (2 * layers + 2 * banks) * polar(d) + (3 * layers) * polar(f)
    kv = 2 * 4 * d
    retained = kv * (1 + 4 * 128 / CONTEXT if name == "yoco" else banks)
    return dict(model_flops=model, muon_flops=optimizer, flops=model + optimizer,
                kv_bytes_written_per_token=banks * kv, kv_bytes_per_token_at_512=int(retained))


def datasets(directory):
    import struct
    from tokenizers import Tokenizer
    from bench_nanogpt import verify as verify_shards

    status = verify_shards()
    binary = ROOT / ".build/temper"
    train = PRIOR / "tokens/windows.jsonl"
    require(sha(TOKENIZER.read_bytes()) == BPE_SHA256 and sha(train.read_bytes()) == WINDOWS_SHA,
            "Expected the original B2 V=8192 tokenizer and windows")
    fit = json.loads((PRIOR / "fit.json").read_bytes())
    require(fit["train_sha256"] == HASHES["train"] and fit["tokenizer_sha256"] == BPE_SHA256,
            "Tokenizer fit provenance changed")
    tok = Tokenizer.from_file(str(TOKENIZER))
    bos, eos = [tok.token_to_id(t) for t in bpe.SPECIALS[:2]]
    rows, _ = bpe.corpus_ids(binary, TOKENIZER, train, 4_691_881)
    require(all(len(row) == CONTEXT for row in rows) and len(rows) == 2048, "Unexpected training IDs")
    with (directory / "train.bin").open("xb") as file:
        for row in rows:
            file.write(struct.pack("<514H", 513, *row, eos))
    require(status["val"]["utf8_bytes"] == 961_928, "Wrong validation shard")
    rows, counts = bpe.corpus_ids(binary, TOKENIZER, DATA / "val.jsonl", 961_928)
    with (directory / "val.bin").open("xb") as file:
        for row in rows:
            for i in range(0, len(row), CONTEXT):
                labels = row[i:i + CONTEXT]
                window = [row[i - 1] if i else bos, *labels]
                file.write(struct.pack(f"<{1+len(window)}H", len(window), *window))
    return counts


def benchmark():
    target = budget("baseline")["flops"] * 880
    settings = {name: round(target / budget(name)["flops"]) for name in ARMS}
    require(max(settings.values()) <= 1024, "Not enough distinct training windows")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        work = Path(tmp)
        counts = datasets(work)
        reports = {}
        for name, steps in settings.items():
            config = dict(MODEL, vocab_size=VOCAB, steps=steps, arm=name)
            (work / "model.json").write_text(json.dumps(config))
            (work / "measured.json").unlink(missing_ok=True)
            native("KV sharing matched compute", TEMPER_KV_BENCH=tmp)
            entry = json.loads((work / "measured.json").read_bytes())
            require(entry["steps"] == steps and entry["train_tokens"] == 1024 * steps and
                    entry["val_tokens"] == counts["tokens"] and entry["first_loss"] > entry["last_loss"],
                    "Training or held-out coverage failed")
            cost = budget(name)
            require(entry["banks"] * 4096 == cost["kv_bytes_written_per_token"] and
                    abs(cost["flops"] * steps / target - 1) < .001, "Compute or KV mismatch")
            bpb = entry["nll"] / (counts["utf8_bytes"] * math.log(2))
            check = bpe.temper(ROOT / ".build/temper", "tokenize", "eval", TOKENIZER,
                               DATA / "val.jsonl", "--nll-nats", str(entry["nll"]))
            require(abs(bpb - check["bpb"]) < 1e-12 and
                    check["token_ids_sha256"] == counts["token_ids_sha256"] and
                    sha((DATA / "val.jsonl").read_bytes()) == HASHES["val"], "Validation changed")
            seconds = entry["wall_ns"] * 1e-9
            reports[name] = dict(**entry, per_step=cost, total_flops=steps * cost["flops"],
                                 wall_s=seconds, tok_s=entry["train_tokens"] / seconds, bpb=bpb)
            print(name, reports[name], flush=True)
            (OUT / f"{name}.json").write_text(json.dumps(reports[name], indent=2))
    return dict(arms=reports, val_sha256=HASHES["val"], val_ids=counts["token_ids_sha256"],
                val_bytes=counts["utf8_bytes"], train_windows=WINDOWS_SHA, tokenizer=BPE_SHA256)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    require(sys.argv[1:] in ([], ["fd"]), "Run without arguments for the full benchmark or fd for probes")
    probes = verify()
    (OUT / "fd.json").write_text(json.dumps(probes, indent=2))
    if len(sys.argv) == 1:
        (OUT / "results.json").write_text(json.dumps(benchmark(), indent=2))
