import os
import signal
import subprocess
import sys
import textwrap
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from utils.checkpoint import (atomic_save, find_latest, load_checkpoint, resolve_resume,
                              save_training_state)


def test_roundtrip(tmp_path):
    p = tmp_path / "a.pt"
    atomic_save({"x": torch.arange(5), "it": 3}, str(p))
    s = load_checkpoint(str(p))
    assert s["it"] == 3 and torch.equal(s["x"], torch.arange(5))
    assert [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")] == []


def _run_killed_save(path):
    """Subprocess overwrites `path` but is SIGKILLed half-way through writing the temp file."""
    code = textwrap.dedent(f"""
        import os, signal, sys, torch
        sys.path.insert(0, {REPO!r})
        from utils import checkpoint as C
        def dying_save(obj, f):
            f.write(b"PARTIAL-CHECKPOINT" * 4096)
            f.flush()
            os.kill(os.getpid(), signal.SIGKILL)
        torch.save = dying_save
        C.atomic_save({{"version": 2}}, {str(path)!r})
    """)
    return subprocess.run([sys.executable, "-c", code])


def test_kill_mid_write_keeps_previous(tmp_path):
    p = tmp_path / "ckpt.pt"
    atomic_save({"version": 1}, str(p))
    r = _run_killed_save(p)
    assert r.returncode == -signal.SIGKILL
    assert load_checkpoint(str(p))["version"] == 1          # previous checkpoint intact
    leftovers = [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")]
    assert leftovers  # the partial temp file exists but was never renamed over the target


def test_kill_during_real_large_save(tmp_path):
    """Kill a genuine large torch.save at a random point; target must stay loadable each time."""
    p = tmp_path / "big.pt"
    atomic_save({"version": 1}, str(p))
    code = textwrap.dedent(f"""
        import sys, torch
        sys.path.insert(0, {REPO!r})
        from utils.checkpoint import atomic_save
        while True:
            atomic_save({{"version": 2, "w": torch.randn(64_000_000)}}, {str(p)!r})
    """)
    for delay in (0.3, 0.7, 1.5):
        proc = subprocess.Popen([sys.executable, "-c", code])
        time.sleep(delay)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        s = load_checkpoint(str(p))
        assert s["version"] in (1, 2)
        if s["version"] == 2:
            assert s["w"].numel() == 64_000_000


def test_find_latest_and_resume(tmp_path):
    run = str(tmp_path / "run")
    assert resolve_resume(run, None) is None
    assert resolve_resume(run, "auto") is None  # nothing to resume yet
    for it in (1000, 2000, 3000):
        save_training_state(run, it, {"w": torch.tensor(float(it))}, keep_last=2)
    # stray temp file must be ignored
    open(os.path.join(run, "checkpoints", ".tmp_zzz.pt"), "wb").write(b"junk")
    latest = find_latest(run)
    assert latest.endswith("iter_0003000.pt")
    assert resolve_resume(run, "auto") == latest
    assert load_checkpoint(latest)["iteration"] == 3000
    kept = sorted(f for f in os.listdir(os.path.join(run, "checkpoints")) if f.startswith("iter_"))
    assert kept == ["iter_0002000.pt", "iter_0003000.pt"]
