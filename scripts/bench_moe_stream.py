#!/usr/bin/env python3
"""Kill one private Metal MoE sweep after a dirty slot hits disk, then retry it."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build/moe-stream"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sweep(work, interrupt=False):
    receipt = work / "receipt.json"
    receipt.unlink(missing_ok=True)
    pidfile = work / "writer.pid"
    pidfile.unlink(missing_ok=True)
    env = dict(os.environ, TEMPER_MOE_BENCH=str(work), BLOOD_NO_VERDICT_CACHE="1",
               TMPDIR=str(work.parent / "tmp"))
    cmd = ["blood", "--db", ".blood/build", "--frozen", "test", "--engine", "native", "--release",
           "-k", "Metal sparse training two-slab", "--timeout", "180", "--show-output"]
    if not interrupt:
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
        return json.loads(receipt.read_bytes())
    # Only the atomic file in this previously empty staging directory
    # can grow during the pass. The reverse sweep writes its last slot first.
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
    try:
        until = time.monotonic() + 180
        while proc.poll() is None and time.monotonic() < until:
            for entry in work.iterdir():
                if entry.name in ("batch.json", "model", "receipt.json", "writer.pid"):
                    continue
                try:
                    size = entry.stat().st_size
                except FileNotFoundError:
                    continue
                if size >= 12 * 1048576:
                    # Blood isolates its native test in a separate process group.
                    # Identify the writer and verify it belongs to this run.
                    pid = int(pidfile.read_text())
                    parents = {int(p): int(pp) for p, pp in
                               (row.split() for row in subprocess.check_output(
                                   ["ps", "-ax", "-o", "pid=,ppid="], text=True).splitlines())}
                    ancestor = pid
                    while ancestor != proc.pid and ancestor > 1:
                        ancestor = parents.get(ancestor, 0)
                    if ancestor != proc.pid:
                        raise RuntimeError("The writer is outside this test run")
                    os.kill(pid, signal.SIGKILL)
                    proc.wait(timeout=30)
                    if proc.returncode == 0 or receipt.exists():
                        raise RuntimeError("Missed the interrupted update")
                    return size
            time.sleep(.001)
        raise RuntimeError("No dirty slot was observed")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        root = Path(directory)
        control = root / "control"
        retry = root / "retry"
        for path in (control, retry, root / "tmp"):
            path.mkdir()
        (control / "batch.json").write_text(json.dumps(dict(step=1, transaction=secrets.randbits(63) + 1)))
        warm = sweep(control)
        shutil.copyfile(control / "model", retry / "model")
        prior = digest(retry / "model")
        batch = json.dumps(dict(step=2, transaction=secrets.randbits(63) + 1))
        for path in (control, retry):
            (path / "batch.json").write_text(batch)
        expected = sweep(control)
        staged = sweep(retry, interrupt=True)
        if digest(retry / "model") != prior:
            raise RuntimeError("Interrupted sweep changed the published generation")
        actual = sweep(retry)
        after = digest(retry / "model")
        if after == prior or after != digest(control / "model"):
            raise RuntimeError("Retry changed state bytes")
        timing = {"overlap_ns", "gpu_ns", "wall_ns"}
        if any(expected[k] != actual[k] for k in actual.keys() - timing):
            raise RuntimeError("Retry changed numerical or I/O results")
        if not actual["loss"] < warm["loss"]:
            raise RuntimeError("Expected a falling next-token loss")
        return dict(initial=warm, uninterrupted=expected, retry=actual, staged_extent=staged,
                    prior_sha256=prior, final_sha256=after, bytes=(control / "model").stat().st_size)


if __name__ == "__main__":
    data = json.dumps(run(), indent=2, allow_nan=False)
    (OUT / "receipt.json").write_text(data + "\n")
    print(data)
