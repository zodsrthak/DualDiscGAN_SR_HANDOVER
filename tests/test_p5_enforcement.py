"""Phase 5 rebuild, Stage 4: the approved pilot / smoke settings are enforced by the training entry point.

CPU only. The refusal tests use the repository config with data paths pointing at empty temporary
folders: the gate must refuse before ANY data is read, so no data is needed (never BSD100 / Urban100,
never real DIV2K). The integration tests use the synthetic data of the env fixture in "test" mode.
"""
import copy
import hashlib
import json
import os
import sys
import types

import pytest
import torch

import pilot.records as rec_mod
import train as train_mod
import trainer as trainer_mod
from pilot.config import (APPROVED, PilotConfigError, allowed_lambdas, validate_config,
                          validate_run_request)
from pilot.identity import build_identity
from pilot.snapshot import IDENTITY_MAY_DIFFER, SnapshotError, load_verified_snapshot
from tests.test_p5_resume import args as run_args, env  # noqa: F401 (env = fixture)
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1, P2 = APPROVED["pilot.stage1_iters"], APPROVED["pilot.stage2_iters"]
S1, S2 = APPROVED["pilot.smoke.stage1_iters"], APPROVED["pilot.smoke.stage2_iters"]
N = APPROVED["pilot.num_images"]
SMOKE_SETS = ["train.val_every=10", "train.val_limit=5", "train.ckpt_every=5", "train.log_every=5"]


# ----------------------------------------------------------------------------- set-up
@pytest.fixture
def repo_cfg(tmp_path):
    """The repository config; data / cache / runs paths point at EMPTY temporary folders."""
    def make(sets=()):
        c = load_config(os.path.join(REPO, "configs/default.yaml"), list(sets))
        c["paths"].update(data_root=str(tmp_path / "data"), cache_root=str(tmp_path / "npy"),
                          runs_root=str(tmp_path / "runs"))
        return c
    return make


def req(tmp_path, mode="pilot", stage=1, arm="baseline", iters=..., limit=N, stage1_iters=None,
        recovery=False, records_dir=None, run="run"):
    """iters=... (default): the approved length for (mode, stage); iters=None: --iters not given."""
    if iters is ...:
        iters = {("pilot", 1): P1, ("pilot", 2): P2, ("smoke", 1): S1, ("smoke", 2): S2}.get((mode, stage))
    if stage == 2 and stage1_iters is None:
        stage1_iters = S1 if mode == "smoke" else P1
    return types.SimpleNamespace(run_dir=str(tmp_path / run), stage=stage, arm=arm, iters=iters, resume=None,
                                 snapshot=str(tmp_path / "s1/final.pt") if stage == 2 else None,
                                 limit_images=limit, run_id=None, records_dir=records_dir,
                                 stage1_iters=stage1_iters, mode=mode, recovery=recovery)


class Tripwire(Exception):
    pass


@pytest.fixture
def tripwires(monkeypatch, tmp_path):
    """Anything a run does after the gate raises Tripwire: reading or building the data, building the
    trainer or an optimizer, creating the records folder."""
    hit = []

    def trip(name):
        def f(*a, **k):
            hit.append(name)
            raise Tripwire(name)
        return f
    monkeypatch.setattr(train_mod, "training_inputs", trip("training_inputs"))
    monkeypatch.setattr(train_mod, "build_identity", trip("build_identity"))
    monkeypatch.setattr(train_mod, "check_finished", trip("check_finished"))
    monkeypatch.setattr(trainer_mod.Trainer, "__init__", trip("Trainer"))
    monkeypatch.setattr(torch.optim, "Adam", trip("Adam"))
    monkeypatch.setattr(rec_mod, "write_record", trip("write_record"))
    return hit


def refused(tmp_path, cfg, a, match, hit):
    with pytest.raises(SystemExit, match=match) as e:
        train_mod.train(a, cfg)
    print(f"\nREFUSED: {e.value}")
    assert hit == [], f"the run went past the gate: {hit}"
    assert not os.path.exists(a.run_dir), "a run folder was created"
    assert not (tmp_path / "npy").exists() and not (tmp_path / "data").exists()
    for d in (rec_mod.DEFAULT_DIR, rec_mod.SMOKE_DEFAULT_DIR):
        assert not os.path.exists(d) or os.listdir(d) == []
    return str(e.value)


def passes_gate(tmp_path, cfg, a, hit):
    """The request is approved: the run proceeds to its first real step (stopped by a tripwire)."""
    with pytest.raises(Tripwire):
        train_mod.train(a, cfg)
    assert hit and hit[0] in ("training_inputs", "check_finished")


# ----------------------------------------------------------------------------- approved requests
def test_repository_config_is_complete_and_known(repo_cfg):
    validate_config(repo_cfg())                 # every key known, every approved value unchanged


@pytest.mark.parametrize("stage,arm,sets", [
    (1, "baseline", []),
    (2, "baseline", []),
    *[(2, "dual", [f"loss.lambda_f={x!r}"]) for x in APPROVED["pilot.lambda_f_grid"]],
    *[(2, "spectral_loss", [f"loss.lambda_fft={x!r}"]) for x in APPROVED["pilot.lambda_fft_grid"]],
])
def test_every_planned_pilot_run_passes_the_gate(tmp_path, repo_cfg, tripwires, stage, arm, sets):
    passes_gate(tmp_path, repo_cfg(sets), req(tmp_path, stage=stage, arm=arm), tripwires)


@pytest.mark.parametrize("stage,arm", [(1, "baseline"), (2, "dual")])
def test_the_approved_smoke_runs_pass_the_gate(tmp_path, repo_cfg, tripwires, stage, arm):
    passes_gate(tmp_path, repo_cfg(SMOKE_SETS), req(tmp_path, "smoke", stage, arm), tripwires)


# ----------------------------------------------------------------------------- refusals before anything exists
BAD = {
    # mode
    "no mode": (dict(mode=None), [], r"needs --mode smoke or --mode pilot"),
    "unknown mode": (dict(mode="final"), [], r"needs --mode smoke or --mode pilot"),
    # stage / arm
    "stage 3": (dict(stage=3, iters=P1), [], r"stage 3 is not 1 or 2"),
    "stage 1 with an arm": (dict(stage=1, arm="dual"), [], r"Stage 1 is the shared G \+ D_s run"),
    "unknown arm": (dict(stage=2, arm="dual_v2"), [], r"arm 'dual_v2' is not one of"),
    # iterations / images / snapshot length
    "default iterations": (dict(iters=None), [], None),           # filled below: --iters is required
    "stage-1 iterations": (dict(iters=P1 - 1), [], r"iterations 1999 != pilot\.stage1_iters = 2000"),
    "stage-2 iterations": (dict(stage=2, iters=P1), [], r"iterations 2000 != pilot\.stage2_iters = 4000"),
    "main-run length": (dict(stage=2, iters=20000), [], r"iterations 20000 != pilot\.stage2_iters"),
    "all images": (dict(limit=None), [], r"training images None != pilot\.num_images = 200"),
    "199 images": (dict(limit=199), [], r"training images 199 != pilot\.num_images"),
    "snapshot length": (dict(stage=2, stage1_iters=10), [], r"Stage-1 snapshot iterations 10 != pilot\.stage1_iters"),
    "stage1-iters at stage 1": (dict(stage1_iters=P1), [], r"--stage1-iters is a Stage-2 option"),
    # lambdas
    "lambda_f off grid": (dict(stage=2, arm="dual"), ["loss.lambda_f=0.003"], r"loss\.lambda_f: 0\.003 .*not an approved"),
    "lambda_fft off grid": (dict(stage=2, arm="spectral_loss"), ["loss.lambda_fft=0.5"], r"loss\.lambda_fft: 0\.5"),
    "unauthorized widening lambda_f": (dict(stage=2, arm="dual"), ["loss.lambda_f=0.001"],
                                       r"loss\.lambda_f: 0\.001 .*needs an authorization .*\(P6\)"),
    "unauthorized widening lambda_fft": (dict(stage=2, arm="spectral_loss"), ["loss.lambda_fft=10.0"],
                                         r"loss\.lambda_fft: 10\.0 .*needs an authorization"),
    "unused lambda changed": (dict(stage=2, arm="dual"), ["loss.lambda_fft=0.001"], r"unused by this arm"),
    "lambda on stage 1": (dict(), ["loss.lambda_f=0.003"], r"loss\.lambda_f: 0\.003"),
    # recovery
    "unauthorized recovery": (dict(stage=2, arm="dual", recovery=True), ["optim.lr_df=2.5e-05"],
                              r"recovery rerun needs the selection procedure's finding .*\(P7\)"),
    "recovery spectral_loss": (dict(stage=2, arm="spectral_loss", recovery=True), [],
                               r"recovery rerun exists only for a pilot Stage-2 dual run"),
    "recovery stage 1": (dict(recovery=True), [], r"recovery rerun exists only for a pilot Stage-2 dual run"),
    "recovery lr_df without recovery": (dict(stage=2, arm="dual"), ["optim.lr_df=2.5e-05"], r"optim\.lr_df"),
    # approved settings
    "lr_g": (dict(), ["optim.lr_g=0.0002"], r"optim\.lr_g"),
    "lr_ds": (dict(stage=2), ["optim.lr_ds=0.0002"], r"optim\.lr_ds"),
    "lr_df": (dict(stage=2, arm="dual"), ["optim.lr_df=0.0001"], r"optim\.lr_df"),
    "lambda_s": (dict(), ["loss.lambda_s=0.01"], r"loss\.lambda_s"),
    "ramp": (dict(stage=2, arm="dual"), ["loss.spectral_ramp_iters=1000"], r"loss\.spectral_ramp_iters"),
    "lr schedule": (dict(stage=2), ["train.lr_milestones_frac=[0.5]"], r"train\.lr_milestones_frac"),
    "validation off": (dict(), ["train.val_every=0"], r"train\.val_every"),
    "validation subset": (dict(), ["train.val_limit=5"], r"train\.val_limit"),
    "seed": (dict(), ["seed=1"], r"seed: 1 != approved 0"),
    "batch": (dict(), ["data.microbatch=8"], r"data\.microbatch"),
    "main-run length key": (dict(), ["train.stage2_iters=4000"], r"train\.stage2_iters: 4000 != 20000"),
    "pilot section": (dict(), ["pilot.num_images=100"], r"pilot\.num_images"),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_unapproved_pilot_request_is_refused_before_anything_is_created(tmp_path, repo_cfg, tripwires, name):
    kw, sets, match = BAD[name]
    if name == "default iterations":
        match = r"iterations None != pilot\.stage1_iters = 2000 \(pass --iters 2000\)"
    refused(tmp_path, repo_cfg(sets), req(tmp_path, **kw), match, tripwires)


@pytest.mark.parametrize("where,value,match", [
    ("loss", {"lambda_x": 1.0}, r"loss\.lambda_x: not an approved key"),
    ("train", {"warmup_iters": 100}, r"train\.warmup_iters: not an approved key"),
    ("generator", {"nb ": 23}, r"generator\.nb : not an approved key"),
    (None, {"extra_section": {"a": 1}}, r"extra_section\.a: not an approved key"),
    ("data", {"num_workers": -1}, r"data\.num_workers: -1 is not a valid non-negative integer"),
    ("paths", {"data_root": None}, r"paths\.data_root: None is not a valid path"),
])
def test_unknown_keys_and_invalid_operational_values_are_refused(tmp_path, repo_cfg, tripwires, where, value, match):
    cfg = repo_cfg()
    (cfg if where is None else cfg[where]).update(value)
    refused(tmp_path, cfg, req(tmp_path), match, tripwires)


def test_missing_key_is_refused(tmp_path, repo_cfg, tripwires):
    cfg = repo_cfg()
    del cfg["loss"]["lambda_fft"]
    refused(tmp_path, cfg, req(tmp_path, stage=2, arm="dual"), r"loss\.lambda_fft: missing", tripwires)


def test_every_problem_is_listed_together(tmp_path, repo_cfg, tripwires):
    msg = refused(tmp_path, repo_cfg(["optim.lr_g=0.0002", "loss.lambda_f=0.003"]),
                  req(tmp_path, stage=2, arm="dual", iters=10, limit=5),
                  r"refused before anything was created", tripwires)
    for part in ("iterations 10", "training images 5", "optim.lr_g", "loss.lambda_f"):
        assert part in msg


# ----------------------------------------------------------------------------- smoke / pilot separation
SMOKE_BAD = {
    "pilot length": (dict(iters=P1), SMOKE_SETS, r"iterations 2000 != pilot\.smoke\.stage1_iters = 10"),
    "pilot stage-2 length": (dict(stage=2, arm="dual", iters=P2), SMOKE_SETS, r"pilot\.smoke\.stage2_iters = 10"),
    "pilot snapshot length": (dict(stage=2, arm="dual", stage1_iters=P1), SMOKE_SETS,
                              r"Stage-1 snapshot iterations 2000 != pilot\.smoke\.stage1_iters = 10"),
    "other arm": (dict(stage=2, arm="spectral_loss"), SMOKE_SETS, r"a smoke Stage 2 uses arm 'dual' only"),
    "baseline stage 2": (dict(stage=2, arm="baseline"), SMOKE_SETS, r"a smoke Stage 2 uses arm 'dual' only"),
    "all validation images": (dict(), SMOKE_SETS[:1] + SMOKE_SETS[2:], r"train\.val_limit: None != smoke value 5"),
    "widening lambda": (dict(stage=2, arm="dual"), SMOKE_SETS + ["loss.lambda_f=0.001"], r"loss\.lambda_f: 0\.001"),
    "recovery": (dict(stage=2, arm="dual", recovery=True), SMOKE_SETS + ["optim.lr_df=2.5e-05"],
                 r"recovery rerun exists only for a pilot"),
    "model setting": (dict(), SMOKE_SETS + ["generator.nb=1"], r"generator\.nb"),
    "zero checkpoint interval": (dict(), SMOKE_SETS + ["train.ckpt_every=0"], r"train\.ckpt_every: 0 != smoke value 5"),
}


@pytest.mark.parametrize("key,bad", [
    ("val_every", 5), ("val_every", 20), ("val_every", 2000), ("val_every", 0), ("val_every", 10.0),
    ("val_every", "10"), ("ckpt_every", 1), ("ckpt_every", 10), ("ckpt_every", 1000), ("ckpt_every", True),
    ("log_every", 1), ("log_every", 10), ("log_every", 100), ("log_every", 5.0),
])
@pytest.mark.parametrize("stage,arm", [(1, "baseline"), (2, "dual")])
def test_smoke_bookkeeping_values_are_exactly_the_approved_ones(tmp_path, repo_cfg, tripwires, key, bad, stage, arm):
    """Smoke: val_every 10, ckpt_every 5, log_every 5 (integers), as in the authorized M8 run list."""
    from pilot.config import SMOKE_BOOKKEEPING
    assert SMOKE_BOOKKEEPING == {"train.val_every": 10, "train.ckpt_every": 5, "train.log_every": 5}
    cfg = repo_cfg(SMOKE_SETS)
    cfg["train"][key] = bad
    refused(tmp_path, cfg, req(tmp_path, "smoke", stage, arm), rf"train\.{key}: {bad!r} != smoke value", tripwires)


@pytest.mark.parametrize("name", sorted(SMOKE_BAD))
def test_smoke_is_only_its_tiny_approved_run(tmp_path, repo_cfg, tripwires, name):
    kw, sets, match = SMOKE_BAD[name]
    refused(tmp_path, repo_cfg(sets), req(tmp_path, "smoke", **kw), match, tripwires)


@pytest.mark.parametrize("stage,arm", [(1, "baseline"), (2, "dual")])
def test_smoke_settings_cannot_run_as_a_pilot(tmp_path, repo_cfg, tripwires, stage, arm):
    # the smoke lengths in pilot mode
    refused(tmp_path, repo_cfg(), req(tmp_path, "pilot", stage, arm, iters=S1 if stage == 1 else S2),
            r"iterations 10 != pilot\.stage", tripwires)
    # the smoke bookkeeping overrides in pilot mode
    refused(tmp_path, repo_cfg(SMOKE_SETS), req(tmp_path, "pilot", stage, arm), r"train\.val_limit", tripwires)


@pytest.mark.parametrize("mode,records,match", [
    ("smoke", "pilot", r"a smoke run may not write completed-run records to the official pilot records"),
    ("pilot", "smoke", r"a pilot run may not write completed-run records to the official smoke records"),
])
def test_smoke_and_pilot_records_are_separate(tmp_path, repo_cfg, tripwires, mode, records, match):
    sets = SMOKE_SETS if mode == "smoke" else []
    a = req(tmp_path, mode, records_dir=rec_mod.OFFICIAL_DIRS[records])
    refused(tmp_path, repo_cfg(sets), a, match, tripwires)


def test_default_records_folder_follows_the_mode(tmp_path, repo_cfg, tripwires):
    assert train_mod.check_run_request(req(tmp_path, "smoke"), repo_cfg(SMOKE_SETS))[2] == rec_mod.SMOKE_DEFAULT_DIR
    assert train_mod.check_run_request(req(tmp_path, "pilot"), repo_cfg())[2] == rec_mod.DEFAULT_DIR
    assert rec_mod.OFFICIAL_DIRS["smoke"] != rec_mod.OFFICIAL_DIRS["pilot"]
    assert rec_mod.DEFAULT_DIR != rec_mod.SMOKE_DEFAULT_DIR       # both redirected by tests/conftest.py


@pytest.mark.parametrize("records", ["pilot", "smoke"])
def test_a_test_run_can_never_write_official_records(tmp_path, env, tripwires, records):
    a = run_args(env.tmp / "run", records_dir=rec_mod.OFFICIAL_DIRS[records])
    with pytest.raises(SystemExit, match=r"a test run may not write completed-run records to the official"):
        train_mod.train(a, env.cfg)
    assert tripwires == [] and not (env.tmp / "run").exists()


def test_the_command_line_offers_only_smoke_and_pilot(tmp_path, monkeypatch, tripwires, capsys):
    base = [os.path.join(REPO, "train.py"), "--stage", "1", "--run-dir", str(tmp_path / "run"),
            "--iters", str(P1), "--limit-images", str(N)]
    monkeypatch.setattr(sys, "argv", base + ["--mode", "test"])
    with pytest.raises(SystemExit) as e:
        train_mod.main()
    assert e.value.code == 2 and "invalid choice: 'test'" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit, match=r"--mode smoke or --mode pilot is required"):
        train_mod.main()
    assert tripwires == [] and not (tmp_path / "run").exists()


def test_command_line_values_reach_the_gate(tmp_path, monkeypatch, tripwires):
    """main() passes the real CLI values: a wrong --iters on the command line is refused."""
    monkeypatch.setattr(sys, "argv", [os.path.join(REPO, "train.py"), "--mode", "pilot", "--stage", "1",
                                      "--run-dir", str(tmp_path / "run"), "--iters", "3000",
                                      "--limit-images", str(N), "--set", f"paths.data_root={tmp_path / 'd'}",
                                      f"paths.cache_root={tmp_path / 'npy'}"])
    with pytest.raises(SystemExit, match=r"iterations 3000 != pilot\.stage1_iters = 2000"):
        train_mod.main()
    assert tripwires == [] and not (tmp_path / "run").exists()


# ----------------------------------------------------------------------------- authorizations (selection procedure)
def test_widening_needs_an_authorization_naming_that_value(repo_cfg):
    kw = dict(mode="pilot", stage=2, arm="dual", total_iters=P2, limit_images=N, stage1_iters=P1)
    cfg = repo_cfg(["loss.lambda_f=0.001"])
    with pytest.raises(PilotConfigError, match=r"needs an authorization"):
        validate_run_request(cfg, **kw)
    with pytest.raises(PilotConfigError, match=r"needs an authorization"):
        validate_run_request(cfg, **kw, widening=(0.05,))           # authorizes another value
    validate_run_request(cfg, **kw, widening=(0.001,))               # the authorized value
    with pytest.raises(PilotConfigError, match=r"not a predefined widening value"):
        validate_run_request(repo_cfg(["loss.lambda_f=0.003"]), **kw, widening=(0.003,))
    with pytest.raises(PilotConfigError, match=r"not a predefined widening value of lambda_f"):
        validate_run_request(repo_cfg(["loss.lambda_f=10.0"]), **kw, widening=(10.0,))   # lambda_fft value
    with pytest.raises(PilotConfigError, match=r"a smoke run never uses widening values"):
        validate_run_request(repo_cfg(SMOKE_SETS + ["loss.lambda_f=0.001"]), mode="smoke", stage=2, arm="dual",
                             total_iters=S2, limit_images=N, stage1_iters=S1, widening=(0.001,))
    grid = APPROVED["pilot.lambda_f_grid"]
    for lam in allowed_lambdas("dual"):           # grid values as they are; widening values with their authorization
        validate_run_request(repo_cfg([f"loss.lambda_f={lam!r}"]), **kw, widening=() if lam in grid else (lam,))


def test_recovery_needs_an_authorization_and_the_recovery_lr(repo_cfg):
    kw = dict(mode="pilot", stage=2, arm="dual", total_iters=P2, limit_images=N, stage1_iters=P1, recovery=True)
    rec_cfg = repo_cfg(["optim.lr_df=2.5e-05", "loss.lambda_f=0.02"])
    with pytest.raises(PilotConfigError, match=r"\(P7\)"):
        validate_run_request(rec_cfg, **kw)
    validate_run_request(rec_cfg, **kw, recovery_authorized=True)
    with pytest.raises(PilotConfigError, match=r"optim\.lr_df: 5e-05 != recovery value 2\.5e-05"):
        validate_run_request(repo_cfg(["loss.lambda_f=0.02"]), **kw, recovery_authorized=True)


def test_train_py_never_authorizes_on_its_own(tmp_path, repo_cfg, monkeypatch, tripwires):
    seen = []
    real = train_mod.validate_run_request

    def spy(cfg, **kw):
        seen.append(kw)
        return real(cfg, **kw)
    monkeypatch.setattr(train_mod, "validate_run_request", spy)
    passes_gate(tmp_path, repo_cfg(["loss.lambda_f=0.02"]), req(tmp_path, stage=2, arm="dual"), tripwires)
    assert seen[0]["widening"] == () and seen[0]["recovery_authorized"] is False


# ----------------------------------------------------------------------------- mode in identity, record, snapshot
def test_mode_and_recovery_are_in_the_identity_the_record_and_final_json(env):
    d = env.tmp / "s1"
    train_mod.train(run_args(d, iters=2), env.cfg)
    fj = json.load(open(d / "final.json"))
    rec = json.load(open(env.records / "s1.json"))
    ident = torch.load(d / "final.pt", weights_only=True)["run_identity"]
    assert fj["mode"] == rec["mode"] == ident["run"]["mode"] == "test"
    assert ident["run"]["recovery"] is False and ident["version"] == 3
    assert "mode" in rec_mod.KEY_FIELDS
    info = [json.loads(ln) for ln in open(d / "run_info.jsonl")][-1]
    assert info["mode"] == "test" and info["recovery"] is False


def test_a_stage1_snapshot_of_another_mode_is_refused(env):
    """A snapshot made in one mode can never start a Stage 2 of another (record and identity)."""
    s1 = env.tmp / "s1"
    train_mod.train(run_args(s1, iters=2), env.cfg)
    ds, cache, val = train_mod.training_inputs(env.cfg, 4)
    for mode in ("smoke", "pilot"):
        ident = build_identity(env.cfg, 2, "dual", 4, 4, ds.pairs, val, cache, snapshot_path=str(s1 / "final.pt"),
                               with_validation=False, mode=mode)
        with pytest.raises(SnapshotError, match=r"record mode: 'test' != expected '" + mode) as e:
            load_verified_snapshot(str(s1 / "final.pt"), env.cfg, ident, str(env.records), 2)
        print(f"\nREFUSED: {e.value}")
    assert "run.mode" not in IDENTITY_MAY_DIFFER and "run.recovery" in IDENTITY_MAY_DIFFER


def test_record_of_another_mode_is_never_replaced(tmp_path):
    r = rec_mod.make_record("x", str(tmp_path / "x"), "smoke", 1, "baseline", 10, "a" * 64, "b" * 64)
    rec_mod.write_record(str(tmp_path / "rec"), r)
    with pytest.raises(rec_mod.RecordError, match=r"record mode: 'smoke' != expected 'pilot'"):
        rec_mod.write_record(str(tmp_path / "rec"), dict(r, mode="pilot"))


# ----------------------------------------------------------------------------- Stage 2: the three arms
def test_stage2_arms_share_data_schedule_and_differ_only_in_their_own_terms(env, monkeypatch):
    """From ONE verified snapshot: identical batches and LR factors in every arm; the spectral weight
    ramps from 0 at Stage-2 iteration 0; D_f trains from iteration 0; each arm logs only its own terms."""
    env.cfg["loss"]["spectral_ramp_iters"] = 2
    s1 = env.tmp / "s1"
    train_mod.train(run_args(s1, iters=2), env.cfg)
    seen = {}
    real_step = trainer_mod.Trainer.train_step

    def step(self, lr, hr, stage2_iter=0, **k):
        df0 = None if self.D_f is None else {n: p.detach().clone() for n, p in self.D_f.named_parameters()}
        log = real_step(self, lr, hr, stage2_iter=stage2_iter, **k)
        df_moved = None if df0 is None else any(not torch.equal(df0[n], p) for n, p in self.D_f.named_parameters())
        seen.setdefault(self.arm, []).append({
            "batch": hashlib.sha256(lr.numpy().tobytes() + hr.numpy().tobytes()).hexdigest(),
            "i": stage2_iter, "lr": [g["lr"] for g in self.opt_g.param_groups], "w": log["spectral_weight"],
            "df_moved": df_moved, "keys": sorted(k for k in log if k.startswith(("g/adv_f", "g/spec", "d_f/")))})
        return log
    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)
    lam = {"baseline": 0.0, "dual": env.cfg["loss"]["lambda_f"], "spectral_loss": env.cfg["loss"]["lambda_fft"]}
    for arm in ("baseline", "dual", "spectral_loss"):
        train_mod.train(run_args(env.tmp / f"s2_{arm}", stage=2, arm=arm, iters=4, snapshot=str(s1 / "final.pt")),
                        env.cfg)
    ref = seen["baseline"]
    for arm, steps in seen.items():
        assert [s["batch"] for s in steps] == [s["batch"] for s in ref], f"{arm}: different data"
        assert [s["lr"] for s in steps] == [s["lr"] for s in ref] == [[1e-4], [1e-4], [5e-5], [2.5e-5]]
        assert [s["i"] for s in steps] == [0, 1, 2, 3]
        assert [s["w"] for s in steps] == pytest.approx([lam[arm] * r for r in (0.0, 0.5, 1.0, 1.0)])
    assert all(s["df_moved"] for s in seen["dual"]) and seen["dual"][0]["w"] == 0.0     # D_f trains at i = 0
    assert seen["baseline"][0]["keys"] == []
    assert all(k.startswith(("g/adv_f", "d_f/")) for k in seen["dual"][0]["keys"]) and seen["dual"][0]["keys"]
    assert seen["spectral_loss"][0]["keys"] == ["g/spec_raw", "g/spec_w"]
    # Stage-1 data continues: Stage-2 iteration 0 is global iteration 2 (not a repeat of Stage 1)
    log = [json.loads(ln) for ln in open(env.tmp / "s2_dual/train_log.jsonl")]
    assert log[0]["global_iter"] == 3 and log[0]["stage_iter"] == 1


# ----------------------------------------------------------------------------- npy cache content
def _stale_cache(env, kind):
    import numpy as np
    train_mod.training_inputs(env.cfg, 4)                 # builds the cache from the verified PNGs
    p = env.tmp / "npy/div2k_train" / f"0002_{kind}.npy"
    a = np.load(p)
    a[0, 0, 0] ^= 1                                       # one value: a stale / edited cache file
    np.save(p, a)
    return p


@pytest.mark.parametrize("kind", ["hr", "lr"])
def test_a_stale_cache_file_is_refused_before_the_run_starts(env, kind):
    p = _stale_cache(env, kind)
    d = env.tmp / "run"
    with pytest.raises(SystemExit, match=r"1 npy cache file\(s\) do not hold the decoded training image: "
                                         rf"data\.train_cache\.0002\.0002_{kind}\.npy") as e:
        train_mod.train(run_args(d, iters=2), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not d.exists() and not (env.records / "run.json").exists()
    p.unlink()                                            # the documented remedy: rebuilt from the PNGs
    train_mod.train(run_args(d, iters=2), env.cfg)
    assert (d / "final.json").exists()


def test_a_cache_file_with_another_shape_or_dtype_is_refused(env):
    import numpy as np
    train_mod.training_inputs(env.cfg, 4)
    p = env.tmp / "npy/div2k_train/0001_lr.npy"
    np.save(p, np.load(p).astype(np.int16))               # same values, other dtype
    ds, cache, _ = train_mod.training_inputs(env.cfg, 4)
    with pytest.raises(train_mod.CacheMismatchError, match=r"0001_lr\.npy"):
        train_mod.verify_cache(ds, cache)
    with pytest.raises(SystemExit, match=r"0001_lr\.npy"):
        train_mod.train(run_args(env.tmp / "run", iters=2), env.cfg)
    assert not (env.tmp / "run").exists()


def test_a_changed_png_is_reported_against_the_manifest_first(env):
    """Image changed, manifest not: the manifest check (identity) speaks first, not the cache check."""
    from tests.test_p5_resume import modify_png
    train_mod.training_inputs(env.cfg, 4)
    modify_png(env.root / "DIV2K/DIV2K_train_HR/0002.png")
    with pytest.raises(Exception, match=r"0002\.png: content SHA-256 .* != manifest"):
        train_mod.train(run_args(env.tmp / "run", iters=2), env.cfg)
    assert not (env.tmp / "run").exists()


# ----------------------------------------------------------------------------- documented commands
def _documented_commands(path):
    import shlex
    return [shlex.split(ln.strip())[2:] for ln in open(os.path.join(REPO, path))
            if ln.strip().startswith("python train.py --mode")]


def test_readme_training_commands_pass_the_gate(monkeypatch, tripwires):
    """The README examples are accepted by the current command line (they stop at the first real step:
    a tripwire, so no data is read and nothing is created)."""
    cmds = _documented_commands("README.md")
    assert len(cmds) == 2 and {c[c.index("--stage") + 1] for c in cmds} == {"1", "2"}
    for argv in cmds:
        monkeypatch.setattr(sys, "argv", [os.path.join(REPO, "train.py"), *argv])
        tripwires.clear()
        with pytest.raises(Tripwire):
            train_mod.main()
        assert tripwires[0] in ("training_inputs", "check_finished")
        assert not os.path.exists(argv[argv.index("--run-dir") + 1])


# ----------------------------------------------------------------------------- review follow-ups
@pytest.mark.parametrize("mode,official", [("smoke", "pilot"), ("pilot", "smoke"), ("test", "pilot"), ("test", "smoke")])
def test_a_folder_inside_another_modes_official_records_is_refused(mode, official):
    inside = os.path.join(rec_mod.OFFICIAL_DIRS[official], "sub", "dir")
    with pytest.raises(rec_mod.RecordError, match=rf"a {mode} run may not write .* official {official} records"):
        rec_mod.check_mode_location(inside, mode)
    if mode != "test":
        rec_mod.check_mode_location(os.path.join(rec_mod.OFFICIAL_DIRS[mode], "sub"), mode)   # its own: allowed


@pytest.mark.parametrize("damage", ["truncated", "pickled object array", "not an npy file"])
def test_an_unreadable_cache_file_is_a_clean_refusal(env, damage):
    import numpy as np
    train_mod.training_inputs(env.cfg, 4)
    p = env.tmp / "npy/div2k_train/0001_hr.npy"
    if damage == "truncated":
        p.write_bytes(p.read_bytes()[:200])
    elif damage == "pickled object array":
        np.save(p, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    else:
        p.write_bytes(b"not an array")
    d = env.tmp / "run"
    with pytest.raises(SystemExit, match=r"data\.train_cache\.0001\.0001_hr\.npy \(.*unreadable") as e:
        train_mod.train(run_args(d, iters=2), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not d.exists()


def test_snapshot_check_needs_a_valid_stage2_mode(env):
    s1 = env.tmp / "s1"
    train_mod.train(run_args(s1, iters=2), env.cfg)
    ds, cache, val = train_mod.training_inputs(env.cfg, 4)
    ident = build_identity(env.cfg, 2, "dual", 4, 4, ds.pairs, val, cache, snapshot_path=str(s1 / "final.pt"),
                           with_validation=False, mode=None)
    with pytest.raises(SnapshotError, match=r"names no valid mode \(None\)"):
        load_verified_snapshot(str(s1 / "final.pt"), env.cfg, ident, str(env.records), 2)


@pytest.mark.parametrize("extra", [["--mode", "pilot"], ["--mode", "smoke"], ["--recovery"]])
def test_data_check_refuses_training_options(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", [os.path.join(REPO, "train.py"), "--run-dir", str(tmp_path / "dc"),
                                      "--data-check", "5", *extra])
    with pytest.raises(SystemExit, match=r"--mode / --recovery are training options"):
        train_mod.main()
    assert not (tmp_path / "dc").exists()
