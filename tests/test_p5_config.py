"""Phase 5 rebuild, Stage 1: pilot configuration validation."""
import copy
import os

import pytest

from pilot.config import (APPROVED, PilotConfigError, allowed_lambdas, get, problems, same,
                          validate_config, validate_run_config)
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def base():
    return load_config(os.path.join(REPO, "configs/default.yaml"))


def setval(cfg, dotted, value):
    *parents, last = dotted.split(".")
    node = cfg
    for p in parents:
        node = node[p]
    node[last] = value


def changed(value):
    """A value that differs from `value` but has a plausible type."""
    if isinstance(value, bool):
        return not value
    if value is None:
        return 50
    if isinstance(value, (int, float)):
        return value * 2 + 1
    if isinstance(value, list):
        return value[:-1] if len(value) > 1 else value + value
    return value + "_x"


# ----------------------------------------------------------------------------- base config
def test_repository_config_is_approved(base):
    validate_config(base)
    assert problems(base) == []


def test_approved_values_match_the_owner_decisions():
    # the values listed in the task / D22, spelled out once more
    a = APPROVED
    assert a["pilot.num_images"] == 200 and a["data.pilot_num_images"] == 200
    assert (a["pilot.stage1_iters"], a["pilot.stage2_iters"]) == (2000, 4000)
    assert a["pilot.lambda_f_grid"] == [0.002, 0.005, 0.02]
    assert a["pilot.lambda_fft_grid"] == [0.01, 0.1, 1.0]
    assert (a["data.effective_batch"], a["data.microbatch"]) == (16, 16)
    assert a["optim.amp"] is True and a["seed"] == 0 and a["loss.lambda_s"] == 0.005
    assert (a["optim.lr_g"], a["optim.lr_ds"], a["optim.lr_df"]) == (1e-4, 1e-4, 5e-5)
    assert a["loss.spectral_ramp_iters"] == 2000
    assert a["pilot.recovery_lr_df"] == 2.5e-5
    assert a["pilot.widen.lambda_f.below"] == [0.001, 0.0005] and a["pilot.widen.lambda_f.above"] == [0.05, 0.1]
    assert a["pilot.widen.lambda_fft.below"] == [0.001, 0.0001]
    assert a["pilot.widen.lambda_fft.above"] == [10.0, 100.0]
    assert a["pilot.max_extra_runs_per_arm"] == 2 and a["pilot.lpips_margin"] == 0.005
    assert a["budget.final_t4_gpu_hours"] == 20


@pytest.mark.parametrize("key", sorted(APPROVED))
def test_every_approved_key_is_enforced(base, key):
    cfg = copy.deepcopy(base)
    setval(cfg, key, changed(get(cfg, key)))
    with pytest.raises(PilotConfigError, match=key.replace(".", r"\.")):
        validate_config(cfg)


def test_missing_key_and_extra_key_are_refused(base):
    cfg = copy.deepcopy(base)
    del cfg["pilot"]["lpips_margin"]
    with pytest.raises(PilotConfigError, match="pilot.lpips_margin: missing"):
        validate_config(cfg)
    cfg = copy.deepcopy(base)
    cfg["pilot"]["lpips_margn"] = 0.005               # misspelt extra key
    with pytest.raises(PilotConfigError, match="not an approved key"):
        validate_config(cfg)


def test_type_mixups_are_refused():
    assert not same(True, 1) and not same(1, True)
    assert not same("0.005", 0.005) and not same(None, 0)
    assert same(1e-4, 0.0001) and same(2000, 2000.0) and same([0.5, 0.75], (0.5, 0.75))


def test_operational_settings_are_not_checked(base):
    cfg = copy.deepcopy(base)
    cfg["paths"]["data_root"] = "/content/DualDiscGAN_SR/data"
    cfg["paths"]["runs_root"] = "/content/drive/MyDrive/runs"
    cfg["data"]["num_workers"] = 2
    validate_config(cfg)


# ----------------------------------------------------------------------------- one run's config
def run_cfg(base, sets):
    return load_config(os.path.join(REPO, "configs/default.yaml"), sets)


@pytest.mark.parametrize("arm", ["dual", "spectral_loss"])
def test_every_grid_and_widening_lambda_is_accepted(base, arm):
    key = {"dual": "lambda_f", "spectral_loss": "lambda_fft"}[arm]
    for lam in allowed_lambdas(arm):
        validate_run_config(run_cfg(base, [f"loss.{key}={lam!r}"]), "pilot", arm)


def test_unapproved_lambda_is_refused(base):
    with pytest.raises(PilotConfigError, match="loss.lambda_f"):
        validate_run_config(run_cfg(base, ["loss.lambda_f=0.003"]), "pilot", "dual")
    with pytest.raises(PilotConfigError, match="loss.lambda_fft"):
        validate_run_config(run_cfg(base, ["loss.lambda_fft=0.5"]), "pilot", "spectral_loss")
    # the arm that does not use a lambda still may not carry an odd value
    with pytest.raises(PilotConfigError, match="unused by this arm"):
        validate_run_config(run_cfg(base, ["loss.lambda_fft=0.001"]), "pilot", "dual")


def test_baseline_and_stage1_config(base):
    validate_run_config(base, "pilot", "baseline")


def test_recovery_lr_df_only_for_recovery_runs(base):
    rec = run_cfg(base, ["optim.lr_df=2.5e-05", "loss.lambda_f=0.02"])
    validate_run_config(rec, "pilot", "dual", recovery=True)
    with pytest.raises(PilotConfigError, match="optim.lr_df"):
        validate_run_config(rec, "pilot", "dual")                      # not declared as recovery
    with pytest.raises(PilotConfigError, match="optim.lr_df"):
        validate_run_config(base, "pilot", "dual", recovery=True)      # declared, but lr_df not changed
    with pytest.raises(PilotConfigError, match="only for the dual arm"):
        validate_run_config(rec, "pilot", "spectral_loss", recovery=True)
    with pytest.raises(PilotConfigError, match="optim.lr_df"):
        validate_run_config(run_cfg(base, ["optim.lr_df=1.0e-5"]), "pilot", "dual", recovery=True)


def test_smoke_may_change_bookkeeping_only(base):
    smoke = run_cfg(base, ["train.val_every=10", "train.val_limit=5", "train.ckpt_every=5", "train.log_every=5"])
    validate_run_config(smoke, "smoke", "dual")
    with pytest.raises(PilotConfigError, match="train.val_every"):
        validate_run_config(smoke, "pilot", "dual")                     # same overrides in pilot mode
    with pytest.raises(PilotConfigError, match="train.val_limit"):
        validate_run_config(run_cfg(base, ["train.val_limit=50"]), "smoke", "dual")
    with pytest.raises(PilotConfigError, match="train.ckpt_every"):
        validate_run_config(run_cfg(base, ["train.val_limit=5", "train.ckpt_every=0"]), "smoke", "dual")
    for bad in (["loss.lambda_s=0.01"], ["optim.lr_g=0.0002"], ["data.microbatch=8"], ["optim.amp=false"]):
        with pytest.raises(PilotConfigError):
            validate_run_config(run_cfg(base, ["train.val_limit=5", *bad]), "smoke", "dual")


def test_unknown_mode_refused(base):
    with pytest.raises(PilotConfigError, match="unknown mode"):
        validate_run_config(base, "final", "baseline")
