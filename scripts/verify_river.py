#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.16.0", "numpy==2.6.0", "safetensors==0.8.0"]
# ///
"""Audit two real Temper steps with independent PyTorch FP64 gradients and SVD updates."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch as T
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
TEXT = ("wood river", "blue sky")
MODEL = dict(model_type="transformer", hidden_size=32, intermediate_size=64, vocab_size=259,
             num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=96,
             sliding_window=2, layer_types=["sliding_attention"] * 3 + ["full_attention"],
             block_attnres=True, torch_dtype="float32",
             polar_express=True)
LR, DECAY = 0.001, 0.01
POLY = ((7.634623016, -21.46339253, 15.46012145),
        (3.191050562, -2.345881227, 0.4775927873),
        (2.231594504, -1.606223771, 0.4120588065))
SIX = ((8.386464162, -24.36964994, 17.72511652),
       (4.142136698, -3.017762819, 0.5524819119),
       (3.927969387, -2.870873962, 0.5360645746),
       (3.274658899, -2.407329269, 0.4844089466),
       (2.276468209, -1.618585634, 0.3983498342),
       (1.892842975, -1.269685804, 0.3769739674))


def rms(x):
    return x * T.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


def loss(w, docs):
    # Rebuild the packed causal mask from document lengths. Every byte predicts
    # the next byte or EOS. Neither offsets nor the boundary are shared.
    ids = T.tensor([i for doc in docs for i in doc[:-1]])
    labels = T.tensor([i for doc in docs for i in doc[1:]])
    pos = T.cat([T.arange(len(doc) - 1) for doc in docs])
    token = T.arange(len(ids))
    past = token[:, None] - token
    visible = (past >= 0) & (past <= pos[:, None])
    angles = T.outer(pos.double(), 1e6 ** (-T.arange(8).double() / 8))
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    x = w["embed_tokens.weight"][ids]
    blocks = [x]

    def read(step, update):
        if step % 4 == 1:
            blocks.append(update)
        else:
            blocks[-1] = blocks[-1] + update
        values = T.stack(blocks)
        scores = rms(values) @ w[f"residual.{step}.weight"]
        return (scores.softmax(0)[..., None] * values).sum(0)

    for layer in range(4):
        prefix = f"layers.{layer}."

        def weight(name):
            return w[prefix + name + ".weight"]

        def project(z, name):
            return z @ weight(name).T

        u = rms(x) * weight("input_layernorm")
        q, k, v = [project(u, f"self_attn.{key}_proj").reshape(len(ids), -1, 16) for key in "qkv"]
        q = rms(q) * weight("self_attn.q_norm")
        k = rms(k) * weight("self_attn.k_norm")

        def rotate(z):
            a, b = z.chunk(2, dim=-1)
            return T.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

        q, k = rotate(q), rotate(k)
        mask = visible & (past < 2) if layer < 3 else visible
        logits = q.transpose(0, 1) @ k.transpose(0, 1).mT / 4
        out = logits.masked_fill(~mask, -T.inf).softmax(-1) @ v.transpose(0, 1)
        attn = project(out.transpose(0, 1).reshape(len(ids), 32), "self_attn.o_proj")
        x = read(2 * layer + 1, attn)
        z = rms(x) * weight("post_attention_layernorm")
        hidden = T.nn.functional.silu(project(z, "mlp.gate_proj")) * project(z, "mlp.up_proj")
        x = read(2 * layer + 2, project(hidden, "mlp.down_proj"))
    scores = (rms(x) * w["norm.weight"]) @ w["lm_head.weight"].T
    return T.nn.functional.cross_entropy(scores, labels)


def polar(x, coefficients=POLY):
    # Apply the scalar polynomial to exact singular values. This exercises
    # normalization independently of Temper's Gram products and epilogues.
    u, s, v = T.linalg.svd(x, full_matrices=False)
    s = s / s.norm(8)
    for a, b, c in coefficients:
        s = s * (a + s.square() * (b + c * s.square()))
    return (u * s) @ v


def update(key, w, grad, moment, steps, eq_columns):
    m = 0.95 * moment + 0.05 * grad
    x = 0.95 * m + 0.05 * grad

    def project(block, chain):
        if eq_columns:
            block = block / (block.square().sum(dim=0, keepdim=True) + 1e-8).sqrt()
        return polar(block, chain)

    if ".self_attn." in key:
        output = key.endswith(".o_proj.weight")
        chain = SIX if steps == 6 else POLY
        # Split O on stored input columns. Keep [out, in] for the SVD.
        axis = 1 if output else 0
        direction = T.cat([project(h, chain) for h in x.split(16, dim=axis)], dim=axis)
    else:
        direction = project(x, POLY)
    return w - LR * (0.2 * math.sqrt(max(w.shape)) * direction + DECAY * w)


def verify(directory, docs, device, steps, eq_columns):
    paths = [directory / "checkpoints" / f"step-{step}.safetensors" for step in (1, 2)]
    before, after = [load_file(path) for path in paths]
    metrics = [json.loads(row) for row in (directory / "metrics.jsonl").read_bytes().splitlines()]
    labels = sum(len(doc) - 1 for doc in docs)
    if len(metrics) != 2 or any(
        m["tokens"] != i * labels or m["optimizer_step"] != i or m["metal_submissions"] != int(device == "metal")
        or m["health"] or not (0 < m["grad_norm"] < 1000 and m["lr"] == LR)
        for i, m in enumerate(metrics, 1)
    ):
        raise ValueError("Expected two unclipped, healthy steps on the requested device")
    w = {k: v.double().requires_grad_() for k, v in before.items() if f"moment.{k}" in before}
    value = loss(w, docs)
    value.backward()
    first, fit, relative, updates = [], [], [], []
    adam, moments, variances = [], [], []
    with T.no_grad():
        for key, x in w.items():
            muon = f"variance.{key}" not in before
            beta = 0.95 if muon else 0.9
            m = before["moment." + key].double()
            next_m = beta * m + (1 - beta) * x.grad
            moments.append(float((after["moment." + key] - next_m).abs().max()))
            # Recover the *actual* average gradient from two successive first moments.
            grad = (after["moment." + key].double() - beta * m) / (1 - beta)
            relative.append(float((grad - x.grad).norm() / x.grad.norm()))
            for full in (True, False):
                h = grad.clone()
                if not full:
                    idx = grad.abs().argmax()
                    h.zero_()
                    h.flatten()[idx] = grad.flatten()[idx]
                norm = h.norm()
                h /= norm
                slopes = []
                for radius in (1e-5, 2e-5):
                    plus = loss(w | {key: x + radius * h}, docs)
                    minus = loss(w | {key: x - radius * h}, docs)
                    slopes.append(float((plus - minus) / (2 * radius * norm)))
                first.append(abs(slopes[0] - 1))
                fit.append(abs((slopes[0] + 4 * slopes[1]) / 5 - 1))
            if muon:
                expected = update(key, x, x.grad, m, steps, eq_columns)
                updates.append(float((after[key] - expected).abs().max()))
            else:
                v = before["variance." + key].double()
                next_v = 0.999 * v + 0.001 * x.grad.square()
                variances.append(float((after["variance." + key] - next_v).abs().max()))
                direction = (next_m / (1 - beta**2)) / ((next_v / (1 - 0.999**2)).sqrt() + 1e-8)
                expected = x - LR * (direction + DECAY * x)
                adam.append(float((after[key] - expected).abs().max()))
    error = abs(metrics[1]["loss"] - value.item())
    report = dict(loss_error=error, probes=len(first), first=max(first), fit=max(fit), relative=max(relative),
                  matrices=len(updates), update_error=max(updates),
                  adam_tensors=len(adam), adam_error=max(adam), moment_error=max(moments),
                  variance_error=max(variances),
                  checkpoints=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
    if (len(first) != 110 or len(updates) != 28 or not error < 1e-4 or
            len(adam) != 27 or not all(e < 1e-4 for e in first + fit + relative) or
            not all(e < 1e-6 for e in updates + adam + moments + variances)):
        raise ValueError(report)
    return report


def run(binary, device, tmp, steps, eq_columns):
    model = tmp / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(MODEL | {"head_polar_steps": steps, "muon_eq_columns": eq_columns}))
    corpus = tmp / "examples.jsonl"
    corpus.write_text("".join(json.dumps({"text": s}) + "\n" for s in TEXT))
    home = tmp / "home"
    command = [binary, "train", corpus, "--model", model, "--device", device, "--recipe", "pretrain",
               "--batch-size", "2", "--iters", "2", "--max-length", "96", "--accumulation", "1",
               "--seed", "731", "--schedule", "constant", "--warmup-steps", "0", "--learning-rate", str(LR),
               "--weight-decay", str(DECAY), "--max-grad-norm", "1000", "--save-every", "1", "--json"]
    result = json.loads(subprocess.check_output(command, env=dict(os.environ, TEMPER_HOME=str(home))))["data"]
    if result["status"] != "succeeded":
        raise ValueError(result["status"])
    return verify(home / "runs" / result["id"], [[*s.encode(), 257] for s in TEXT], device, steps, eq_columns)


if __name__ == "__main__":
    T.set_num_threads(1)
    binary = Path(os.environ.get("TEMPER", ROOT / ".build/temper-aot")).resolve()
    for device in (("cpu", "metal") if sys.platform == "darwin" else ("cpu",)):
        for steps, eq_columns in ((3, False), (6, False), (3, True)):
            with tempfile.TemporaryDirectory() as tmp:
                result = run(binary, device, Path(tmp), steps, eq_columns)
                print(device, steps, json.dumps(dict(result, muon_eq_columns=eq_columns), allow_nan=False))
