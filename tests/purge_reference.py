"""Cross-check native PURGE receipts with direct FP64 reconstruction."""
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def loss(kept):
    total = 0.0
    for i in range(11):
        ranks = [(3 * i + 5 * j) % 7 for j in range(7)]
        active = [j for j, expert in enumerate(ranks) if expert in kept][:2]

        def output(indices, c):
            return sum((9-j) * ((i+1)*(j+3)*(c+5) % 23) / 7 for j in indices) / sum(
                9-j for j in indices
            )

        total += sum((output(active, c) - output([0, 1], c))**2 for c in range(4))
    return total / 11


def verify_math(native):
    experts = set(range(7))
    q, m = native["q"], native["m"]
    errors = []
    for count in (1, 2):
        for removed in itertools.combinations(experts, count):
            pred = sum(q[i*7+j] for i in removed for j in removed)
            errors.append(abs(pred - loss(experts.difference(removed))))
    assert max(errors) < 1e-11
    assert all(q[i*7+j] == q[j*7+i] for i in experts for j in experts)
    assert native["projection"] == [0, .25, .25, .5, 1, 1]
    assert all(0 <= v <= 1 for v in m) and abs(sum(m)-4) < 1e-12
    grad = [2 * (sum(q[7*i+j]*m[j] for j in experts) + native["shift"]*m[i])
            for i in experts]
    gap = max(g for g, v in zip(grad, m) if v > 1e-10) - min(
        g for g, v in zip(grad, m) if v < 1-1e-10
    )
    assert gap < 1e-7

    kept = {0, 1, 2}
    history = [loss(kept)]
    while True:
        best, a, b = min((loss(kept - {a} | {b}), a, b)
                         for a in kept for b in experts-kept)
        if best >= history[-1] - 1e-12:
            break
        kept = kept - {a} | {b}
        history.append(best)
    assert native["mask"] == [i in kept for i in range(7)]
    assert len(history) == len(native["history"]) > 1
    assert all(a > b for a, b in zip(native["history"], native["history"][1:]))
    swap_error = max(abs(a-b) for a, b in zip(history, native["history"]))
    assert swap_error < 1e-11

    shares = [n*w for n, w in zip([4, 3, 2], native["weights"])]
    assert max(abs(a-b) for a, b in zip(shares, [.45, .45, .1])) < 1e-15
    # Diagonal R=(1,4), C=(9,1). At equality 8*m0^2 = 3*m1^2.
    root = math.sqrt(3/8)
    alpha_error = abs(native["threshold"] - (4-root)/(3+8*root))
    assert alpha_error <= 2**-24
    print(f"max Q error {max(errors):.12g}, KKT gap {gap:.12g}, "
          f"swap error {swap_error:.12g}, alpha error {alpha_error:.12g}")
    print("direct swap losses", history)


def tensors(path):
    raw = path.read_bytes()
    end = 8 + struct.unpack_from("<Q", raw)[0]
    table = json.loads(raw[8:end])
    cursor = 0
    result = {}
    for key, entry in table.items():
        first, last = entry["data_offsets"]
        assert first == cursor
        result[key] = (entry["shape"], entry["dtype"], raw[end+first:end+last])
        cursor = last
    assert cursor + end == len(raw)
    return result


def floats(plane):
    _, dtype, raw = plane
    if dtype == "BF16":
        return [v for (v,) in struct.iter_unpack(
            "<f", b"".join(b"\0\0" + raw[i:i+2] for i in range(0, len(raw), 2)))]
    return [v for (v,) in struct.iter_unpack("<f" if dtype == "F32" else "<e", raw)]


def infer(bank, fmt):
    x = [(i-16)/32 for i in range(32)]
    prefix = "layers.0.mlp."

    def project(values, inp):
        return [sum(a*b for a, b in zip(values[i:i+32], inp))
                for i in range(0, len(values), 32)]

    def expert(name, e, inp):
        base = prefix + "switch_mlp." + name + "_proj."
        plane = bank[base+"weight"]
        if plane[1] == "U32":
            bits = int(fmt[1:])
            codes = [(v >> shift) & ((1 << bits)-1)
                     for v in plane[2] for shift in range(0, 8, bits)]
            scales = floats(bank[base+"scales"])
            offsets = floats(bank[base+"biases"])
            values = [q*scales[i//32]+offsets[i//32] for i, q in enumerate(codes)]
        else:
            values = floats(plane)
        return project(values[1024*e:1024*(e+1)], inp)

    sigmoid = lambda v: 1 / (1 + math.exp(-v))
    probs = [sigmoid(v) for v in project(floats(bank[prefix+"gate.weight"]), x)]
    bias = floats(bank[prefix+"gate.bias"])
    active = sorted(range(3), key=lambda i: -(probs[i]+bias[i]))[:2]
    result = [0.0]*32
    for e in active:
        gate, up = expert("gate", e, x), expert("up", e, x)
        mid = [4*math.tanh(g/4)*sigmoid(g)*25*math.tanh(u/25) for g, u in zip(gate, up)]
        scale = 8*probs[e]/sum(probs[i] for i in active)
        result = [a + scale*b for a, b in zip(result, expert("down", e, mid))]
    return result


def verify_slice(directory, fmt):
    src = tensors(directory / (fmt + ".src"))
    dst = tensors(directory / (fmt + ".dst"))
    assert src.keys() == dst.keys()
    for key, (shape, dtype, raw) in src.items():
        if "shared_expert" in key:
            assert dst[key] == src[key]
            continue
        assert shape[0] == 6 and len(raw) % 6 == 0
        stride = len(raw)//6
        expected = b"".join(raw[i*stride:(i+1)*stride] for i in [1, 3, 5])
        assert dst[key] == ([3]+shape[1:], dtype, expected)
    output = json.loads((directory / (fmt + ".json")).read_text())
    assert len(output) == 32
    error = max(abs(a-b) for a, b in zip(output, infer(dst, fmt)))
    assert error < 1e-6
    print(f"{fmt} byte-exact, max inference error {error:.12g}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["blood", "--db", ".blood/build", "--frozen", "test",
                        "--engine", "native", "-k", "PURGE native reference"],
                       env=dict(os.environ, TEMPER_PURGE_FIXTURES=tmp,
                                BLOOD_NO_VERDICT_CACHE="1"), check=True)
        directory = Path(tmp)
        verify_math(json.loads((directory / "native.json").read_text()))
        for fmt in ["F32", "F16", "BF16", "Q4", "Q8"]:
            verify_slice(directory, fmt)
