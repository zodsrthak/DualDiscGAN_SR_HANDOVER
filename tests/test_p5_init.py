"""Phase 5: the init checkpoint is read once, hash-verified, and exactly those bytes are loaded
(weights_only=True). CPU only, tiny generators, no network, no test-set data.
"""
import builtins
import hashlib
import os

import pytest
import torch

import models as models_mod
import train as train_mod
import trainer as trainer_mod
from models import InitCheckpointError, RRDBNet, load_verified_init
from tests.test_p5_resume import args, env, sha  # noqa: F401 (env = fixture)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INIT = os.path.join(REPO, "pretrained/init/RRDB_PSNR_x4.pth")


def small(seed=0):
    torch.manual_seed(seed)
    return RRDBNet(nf=16, nb=2, gc=8)


def saved(tmp_path, name, seed):
    p = tmp_path / name
    torch.save(small(seed).state_dict(), p)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def same_sd(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


class Payload:
    """Unpickling this calls open(marker, 'w'): proof of code execution if it ever happens."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


@pytest.fixture
def spy_load(monkeypatch):
    """Record every torch.load made by models.py (its kwargs) and allow a hook before it runs."""
    calls, hooks = [], []
    real = torch.load

    def load(*a, **k):
        calls.append(k)
        for h in hooks:
            h()
        return real(*a, **k)
    monkeypatch.setattr(models_mod.torch, "load", load)
    return calls, hooks


# ----------------------------------------------------------------------------- correct hash
def test_correct_hash_loads_exactly_the_file(tmp_path, spy_load):
    calls, _ = spy_load
    p, h = saved(tmp_path, "init.pth", seed=1)
    g = small(seed=2)
    rng = torch.get_rng_state()
    rep = load_verified_init(g, str(p), expected_sha256=h)
    assert torch.equal(torch.get_rng_state(), rng)                     # loading draws no random numbers
    assert rep["sha256"] == h and rep["missing_keys"] == [] and rep["inferred_arch"]["nb"] == 2
    assert calls == [{"map_location": "cpu", "weights_only": True}]    # one restricted load, nothing else
    assert same_sd(g.state_dict(), torch.load(p, weights_only=True))   # values of the file, bit-exact


@pytest.mark.skipif(not os.path.exists(INIT), reason="init checkpoint not downloaded")
def test_real_init_checkpoint_same_as_previous_loading():
    """The pinned RRDB_PSNR_x4 init: parameters, outputs and RNG state are identical to the previous
    two-read loading (torch.load of the path, then strict load_state_dict)."""
    from pilot.config import INIT_SHA256
    from utils.runinfo import load_config
    cfg = load_config(os.path.join(REPO, "configs/default.yaml"))
    torch.manual_seed(5)
    old = models_mod.build_generator(cfg)
    old.load_state_dict(torch.load(INIT, map_location="cpu", weights_only=True), strict=True)
    rng_old = torch.get_rng_state()
    torch.manual_seed(5)
    new = models_mod.build_generator(cfg)
    rep = load_verified_init(new, INIT, expected_sha256=INIT_SHA256)
    assert rep["sha256"] == INIT_SHA256
    assert torch.equal(torch.get_rng_state(), rng_old)
    assert same_sd(old.state_dict(), new.state_dict())
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(old(x), new(x))


# ----------------------------------------------------------------------------- refusals
def test_incorrect_hash_is_refused_before_loading(tmp_path, spy_load):
    calls, _ = spy_load
    p, _ = saved(tmp_path, "init.pth", seed=1)
    g = small(seed=2)
    before = {k: v.clone() for k, v in g.state_dict().items()}
    with pytest.raises(InitCheckpointError, match=r"SHA-256 [0-9a-f]{64} != expected 0{64}; nothing was loaded"):
        load_verified_init(g, str(p), expected_sha256="0" * 64)
    assert calls == []                                                  # never deserialised
    assert same_sd(g.state_dict(), before)                              # model untouched


def test_malicious_payload_never_executes(tmp_path, spy_load):
    calls, _ = spy_load
    marker, control = tmp_path / "PAYLOAD_EXECUTED", tmp_path / "CONTROL_EXECUTED"
    torch.save({"x": Payload(str(control))}, tmp_path / "control.pth")
    torch.load(tmp_path / "control.pth", weights_only=False)
    assert control.exists()                                             # the payload is real
    p = tmp_path / "init.pth"
    torch.save({"conv_first.weight": Payload(str(marker))}, p)
    calls.clear()                                                       # count only the loader's calls
    with pytest.raises(InitCheckpointError, match="!= expected"):     # wrong hash: not deserialised
        load_verified_init(small(), str(p), expected_sha256="0" * 64)
    with pytest.raises(InitCheckpointError, match=r"cannot be loaded as plain weights \(weights_only=True\)"):
        load_verified_init(small(), str(p), expected_sha256=sha(p))   # even with a matching hash
    with pytest.raises(InitCheckpointError, match="cannot be loaded as plain weights"):
        load_verified_init(small(), str(p))                            # and without an expected hash
    assert not marker.exists()
    assert len(calls) == 2 and all(k.get("weights_only") is True for k in calls)   # no unrestricted retry


def test_non_tensor_content_is_refused(tmp_path):
    p = tmp_path / "init.pth"
    torch.save({"conv_first.weight": [1.0, 2.0]}, p)
    with pytest.raises(InitCheckpointError, match="not a plain state dict of tensors"):
        load_verified_init(small(), str(p), expected_sha256=sha(p))


def test_replacement_after_verification_cannot_change_what_is_loaded(tmp_path, spy_load, monkeypatch):
    """The file is swapped for another valid checkpoint after it was read and verified (just before
    deserialisation): the model still receives exactly the verified bytes, and the file was opened
    only once."""
    calls, hooks = spy_load
    p, h = saved(tmp_path, "init.pth", seed=1)
    original = torch.load(p, weights_only=True)
    other, _ = saved(tmp_path, "other.pth", seed=3)
    calls.clear()
    hooks.append(lambda: os.replace(other, p))                         # swap at deserialisation time
    opened = []
    real_open = builtins.open

    def counting_open(f, *a, **k):
        if os.path.abspath(str(f)) == os.path.abspath(str(p)):
            opened.append(a[0] if a else k.get("mode"))
        return real_open(f, *a, **k)
    monkeypatch.setattr(models_mod, "open", counting_open, raising=False)
    g = small(seed=2)
    rep = load_verified_init(g, str(p), expected_sha256=h)
    assert rep["sha256"] == h and opened == ["rb"] and len(calls) == 1  # one read, one restricted load
    assert sha(p) != h                                                  # the file on disk did change
    assert same_sd(g.state_dict(), original)                            # ...but the verified bytes were used


def test_wrong_architecture_is_refused(tmp_path):
    p = tmp_path / "init.pth"
    torch.save(RRDBNet(nf=16, nb=3, gc=8).state_dict(), p)
    with pytest.raises(InitCheckpointError, match="does not match RRDBNet"):
        load_verified_init(small(), str(p), expected_sha256=sha(p))


# ----------------------------------------------------------------------------- in a Stage-1 run
def test_stage1_loads_the_identity_bytes(env, spy_load):
    calls, _ = spy_load
    d = env.tmp / "run"
    train_mod.train(args(d, iters=1), env.cfg)
    assert calls and all(k.get("weights_only") is True for k in calls)
    info = [__import__("json").loads(ln) for ln in open(d / "run_info.jsonl")][-1]
    assert info["init_sha256"] == env.cfg["generator"]["init_sha256"]


def test_init_replaced_after_the_identity_was_computed_is_refused(env, monkeypatch):
    """The init file changes between the run-identity hash and the load: the run stops before any
    training state exists (previously this second read would have loaded the new file)."""
    init = env.cfg["generator"]["init_checkpoint"]
    other = env.tmp / "other_init.pth"
    torch.manual_seed(9)
    torch.save(models_mod.build_generator(env.cfg).state_dict(), other)
    real_init = trainer_mod.Trainer.__init__

    def init_then_swap(self, *a, **k):
        real_init(self, *a, **k)
        os.replace(other, init)                                         # after identity, before the load
    monkeypatch.setattr(trainer_mod.Trainer, "__init__", init_then_swap)
    d = env.tmp / "run"
    with pytest.raises(SystemExit, match=r"init checkpoint .*SHA-256 .* != expected .*nothing was loaded"
                                         r".*changed after the run identity was computed") as e:
        train_mod.train(args(d, iters=1), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not (d / "checkpoints").exists() and not (d / "final.pt").exists()


def test_pin_mismatch_still_refused(env):
    env.cfg["generator"]["init_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match=r"init checkpoint hash [0-9a-f]{64} != pinned 0{64}"):
        train_mod.train(args(env.tmp / "run", iters=1), env.cfg)
