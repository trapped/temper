#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy==2.6.0", "safetensors==0.8.0"]
# ///
"""Independent float64 central differences for every draft parameter."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build/draft"
D = 8
TEMPERATURE = 1.25


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ff(w, x, prefix, bias):
    h = rms(x) * (w[prefix + "post_attention_layernorm.weight"] + bias)
    p = prefix + "mlp."
    gate = h @ w[p + "gate_proj.weight"].T
    up = h @ w[p + "up_proj.weight"].T
    return x + (gate * sigmoid(gate) * up) @ w[p + "down_proj.weight"].T


def rope(x):
    left, right = np.split(x, 2, axis=-1)
    angle = np.arange(len(x))[:, None] * 1e6 ** (-2 * np.arange(D // 2) / D)
    c, s = np.cos(angle), np.sin(angle)
    return np.concatenate([left * c - right * s, left * s + right * c], axis=-1)


def attention(w, h, p, causal):
    q, k, v = (h @ w[p + key + "_proj.weight"].T for key in "qkv")
    if causal:
        q, gate = np.split(q, 2, axis=-1)
        q = rope(rms(q) * (1 + w[p + "q_norm.weight"]))
        k = rope(rms(k) * (1 + w[p + "k_norm.weight"]))
    scores = q @ k.T / np.sqrt(D)
    if causal:
        scores[np.triu_indices(len(h), 1)] = -np.inf
    y = softmax(scores) @ v
    if causal:
        y *= sigmoid(gate)
    return y @ w[p + "o_proj.weight"].T


def delta(w, h, p):
    def proj(name):
        return h @ w[p + "in_proj_" + name + ".weight"].T

    # Causal depthwise filter followed by a recurrent outer-product update.
    frame = np.pad(proj("qkv"), ((3, 0), (0, 0)))
    taps = w[p + "conv1d.weight"][:, 0]
    conv = np.sum(np.lib.stride_tricks.sliding_window_view(frame, 4, axis=0) * taps, axis=-1)
    q, k, v = np.split(conv * sigmoid(conv), 3, axis=-1)
    for x in (q, k):
        x /= np.sqrt((x * x).sum(axis=-1, keepdims=True) + 1e-6)
    decay = np.exp(-np.exp(w[p + "A_log"]) * np.logaddexp(proj("a") + w[p + "dt_bias"], 0))
    beta = sigmoid(proj("b"))
    memory = np.zeros((D, D))
    outputs = []
    for i in range(len(h)):
        memory *= decay[i]
        memory += beta[i] * np.outer(k[i], v[i] - k[i] @ memory)
        outputs.append(q[i] @ memory / np.sqrt(D))
    z = proj("z")
    y = rms(np.array(outputs)) * w[p + "norm.weight"] * z * sigmoid(z)
    return y @ w[p + "out_proj.weight"].T


def standalone(w, inputs):
    x = inputs.copy()
    for i in range(2):
        p = f"layers.{i}."
        h = rms(x) * (1 + w[p + "input_layernorm.weight"])
        if i == 0:
            x += delta(w, h, p + "linear_attn.")
        else:
            x += attention(w, h, p + "self_attn.", True)
        x = ff(w, x, p, 1)
    return rms(x) * (w["norm.weight"] + 1)


def conditioned(w, inputs, taps, flash, rotated):
    # The fixture has supervised runs [1..4] and [6..7]. Explicit
    # windows make this check independent of the native scheduler.
    if rotated:  # phase 2 at width 3
        blocks = [(1, 1), (2, 3), (6, 1), (7, 1)]
    else:
        blocks = [(1, 3), (4, 1), (6, 2)]
    anchors = [start - 1 for start, _ in blocks]
    prior = rms(taps[anchors]).reshape(len(blocks), -1) @ w["fusion.weight"].T
    result = np.zeros_like(inputs)
    for t in range(1 if flash else 3):
        h = inputs[[min(i + t, i + length - 1) for i, length in blocks]] + prior / np.sqrt(D)
        if flash:
            h = h[:, None, :] + w["mask_positions.weight"][None, :, :]
        for i in range(2):
            p = f"layers.{i}."
            if flash:
                y = rms(h) * w[p + "input_layernorm.weight"]
                h += np.stack([attention(w, block, p + "self_attn.", False) for block in y])
            h = ff(w, h, p, 0)
        prior = rms(h) * w["norm.weight"]
        for j, (start, length) in enumerate(blocks):
            if flash:
                result[start : start + length] = prior[j, :length]
            elif t < length:
                result[start + t] = prior[j]
    return result


def objective(data, arch, loss, rotated):
    ids = data["ids"].astype(int)
    learn = data["learn"].astype(bool)
    teacher = data["teacher"][learn]
    top = np.argsort(-teacher, axis=1, kind="stable")[:, :11]
    omitted = np.ones(teacher.shape, dtype=bool)
    np.put_along_axis(omitted, top, False, axis=1)

    def partition(logits):
        # Independent dense softmax, then marginalize all omitted IDs.
        probs = softmax(logits / TEMPERATURE)
        keep = np.take_along_axis(probs, top, axis=1)
        tail = (probs * omitted).sum(axis=1, keepdims=True)
        return np.concatenate([keep, tail], axis=1)

    p = partition(teacher)

    def kl(a, b):
        return np.sum(a * np.log(a / b))

    def evaluate():
        shared = "frozen.lookup" in data
        inputs = data["frozen.lookup" if shared else "embed_tokens.weight"][ids]
        head = data["frozen.head" if shared else "embed_tokens.weight"]
        if "embed_proj.weight" in data:
            inputs = inputs @ data["embed_proj.weight"].T
        if arch == "standalone":
            y = standalone(data, inputs)
        else:
            y = conditioned(data, inputs, data["taps"], arch == "dflash", rotated)
        if "head_proj.weight" in data:
            y = y @ data["head_proj.weight"].T
        logits = y[learn] @ head.T
        if shared:
            logits = 2.0 * np.tanh(logits * 1.25 / 2.0)
        q = partition(logits)
        if loss == "forward-kl":
            return kl(p, q)
        if loss == "reverse-kl":
            return kl(q, p)
        mid = (p + q) / 2
        return (kl(p, mid) + kl(q, mid)) / 2

    return evaluate


def verify(path):
    arch, loss = path.stem.split("-", 1)
    rotated = loss.startswith("rotated-")
    if rotated or loss.startswith(("shared-", "direct-")):
        loss = loss.split("-", 1)[1]
    data = {k: v.astype(np.float64) for k, v in load_file(path).items()}
    score = objective(data, arch, loss, rotated)
    error = abs(score() - data["objective"][0])
    if not error <= 1e-5:
        raise ValueError(f"{path.stem} forward mismatch {error}")
    report = {}
    count = 0
    for name in sorted(k[5:] for k in data if k.startswith("grad.")):
        w, g = data[name], data["grad." + name]
        numerical = np.empty_like(w)
        step = 1e-5
        for index in np.ndindex(w.shape):
            saved = w[index]
            w[index] = saved + step
            plus = score()
            w[index] = saved - step
            minus = score()
            w[index] = saved
            numerical[index] = (plus - minus) / (2 * step)
        count += w.size
        norm = np.linalg.norm(numerical)
        rel = np.linalg.norm(g - numerical) / norm
        peak = np.max(np.abs(g - numerical))
        if not (norm > 0 and rel <= 1e-5 and peak <= 1e-5):
            raise ValueError(f"{path.stem} {name} relative L2 {rel}, max abs {peak}")
        report[name] = dict(relative_l2=rel, max_abs=peak)
    print(path.stem, count, max(v["relative_l2"] for v in report.values()), flush=True)
    return dict(parameters=count, loss_error=error, tensors=report)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        subprocess.run(
            ["blood", "--db", ".blood/build", "--frozen", "test", "--engine", "native",
             "--release", "-k", "draft numerical gradients"],
            cwd=ROOT, check=True, env=dict(os.environ, TEMPER_DRAFT_FD=work, BLOOD_NO_VERDICT_CACHE="1"),
        )
        files = sorted(Path(work).glob("*.safetensors"))
        expected = {
            f"{arch}-{mode}{loss}"
            for arch in ("eagle", "dflash", "standalone")
            for mode in (("",) if arch == "standalone" else ("", "shared-", "direct-"))
            for loss in ("forward-kl", "reverse-kl", "js")
        }
        expected.update({"eagle-rotated-forward-kl", "dflash-rotated-forward-kl"})
        if {p.stem for p in files} != expected:
            raise RuntimeError("Incomplete architecture, sharing mode or loss coverage")
        result = {p.stem: verify(p) for p in files}
    (OUT / "gradients.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
