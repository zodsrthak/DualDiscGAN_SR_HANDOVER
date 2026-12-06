"""Behavioural regression test for the init-checkpoint check-then-use gap (Stage-1 start).

Uses only names that existed before the fix (train.train, Trainer, torch.load, builtins.open), so
it runs against the old two-read implementation too, and fails there for the behavioural reason:
the init file was hashed in one read and deserialised from a second read of the path, so a file
replaced in between reached the model. Required now, from the moment the run identity exists:

  - the init checkpoint is opened exactly once (no second read),
  - the bytes that were hashed are exactly the bytes given to torch.load(weights_only=True),
  - replacing the file after it was read cannot change what the generator receives.

CPU only, tiny generator, synthetic data, no network.
"""
import builtins
import hashlib
import io
import os

import pytest
import torch

import models as models_mod
import train as train_mod
import trainer as trainer_mod
from tests.test_p5_resume import args, env  # noqa: F401 (env = fixture)


class StopAfterInitLoad(Exception):
    pass


def test_init_checkpoint_is_read_once_and_exactly_the_verified_bytes_are_loaded(env, monkeypatch):
    init = os.path.abspath(env.cfg["generator"]["init_checkpoint"])
    pinned = env.cfg["generator"]["init_sha256"]
    original = torch.load(init, map_location="cpu", weights_only=True)
    other = env.tmp / "other_init.pth"                       # a valid but different checkpoint
    torch.manual_seed(123)
    torch.save(models_mod.build_generator(env.cfg).state_dict(), other)
    assert hashlib.sha256(other.read_bytes()).hexdigest() != pinned

    phase = {"after_identity": False}
    opens, loads, loaded_into_g = [], [], []

    real_open = builtins.open

    def recording_open(file, *a, **k):
        if phase["after_identity"] and isinstance(file, (str, bytes, os.PathLike)) \
                and os.path.abspath(os.fsdecode(file)) == init:
            opens.append(a[0] if a else k.get("mode", "r"))
        return real_open(file, *a, **k)

    real_trainer_init = trainer_mod.Trainer.__init__

    def trainer_init(self, *a, **k):          # the run identity (and its init hash) exists by now
        real_trainer_init(self, *a, **k)
        phase["after_identity"] = True

    real_load = torch.load

    def recording_load(f, *a, **k):
        if phase["after_identity"] and not loads:
            data = f.getvalue() if isinstance(f, io.BytesIO) else None
            loads.append({"source": "in-memory bytes" if data is not None else f"path {f}",
                          "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                          "weights_only": k.get("weights_only")})
            os.replace(other, init)           # the file is replaced after it was read and verified
        return real_load(f, *a, **k)

    real_load_state_dict = models_mod.RRDBNet.load_state_dict

    def recording_load_state_dict(self, sd, *a, **k):
        out = real_load_state_dict(self, sd, *a, **k)
        if phase["after_identity"]:
            loaded_into_g.append({n: t.detach().clone() for n, t in self.state_dict().items()})
            raise StopAfterInitLoad()         # nothing after the init load is needed
        return out

    monkeypatch.setattr(builtins, "open", recording_open)
    monkeypatch.setattr(trainer_mod.Trainer, "__init__", trainer_init)
    monkeypatch.setattr(torch, "load", recording_load)
    monkeypatch.setattr(models_mod.RRDBNet, "load_state_dict", recording_load_state_dict)

    with pytest.raises(StopAfterInitLoad):
        train_mod.train(args(env.tmp / "run", iters=1), env.cfg)

    # 1. opened exactly once between verification and deserialisation (no second read)
    assert opens == ["rb"], f"init checkpoint opened {len(opens)} time(s) after the run identity: {opens}"
    # 2. the hashed bytes themselves go to the restricted loader
    assert loads and loads[0]["source"] == "in-memory bytes", \
        f"init deserialised from {loads[0]['source'] if loads else 'nothing'}, not from the verified bytes"
    assert loads[0]["sha256"] == pinned and loads[0]["weights_only"] is True
    # 3. the replacement made after the read did not reach the generator
    assert hashlib.sha256(open(init, "rb").read()).hexdigest() != pinned        # it was replaced
    assert list(loaded_into_g[0]) == list(original) and all(
        torch.equal(loaded_into_g[0][n], original[n]) for n in original), \
        "the generator received the replaced file, not the verified bytes"
