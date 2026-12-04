"""Phase 5 (pilot) safety tests, CPU only, synthetic data (never DIV2K test sets, never BSD100/Urban100).

M1  resume refuses a changed config / iteration count / image limit; fresh run refuses a used folder
M2  a validation interrupted at a checkpoint is redone on --resume (also the final one)
M3  Stage 2 refuses an unfinished snapshot, a different image limit, different model/data settings
    resume is exact: 2 + 2 resumed iterations == 4 straight iterations
M4  driver: run plan, widening/recovery limits, status detection, skipping, end-to-end smoke run
M5  selection rule: inclusive boundary, smaller-λ tie-break, no-qualifier fallback, widening, collapse
"""
import json
import os
import shutil
import subprocess
import sys
import types

import pytest
import torch
import yaml

import train as train_mod
from tests.conftest import REPO

sys.path.insert(0, os.path.join(REPO, "scripts"))
import pilot_select  # noqa: E402
import run_pilot  # noqa: E402


# ----------------------------------------------------------------------------- tiny setup
@pytest.fixture
def tiny(cfg, tmp_path, synth_root):
    """cfg for a tiny generator on the synthetic data, with a matching tiny 'init' checkpoint."""
    from models import build_generator
    c = cfg
    c["generator"].update(nf=8, nb=1, gc=4)
    c["data"].update(effective_batch=2, microbatch=2, lr_crop=16, hr_crop=64)
    c["optim"]["amp"] = False
    c["spectral_map"]["stats_file"] = os.path.join(REPO, "configs/spectral_stats.json")
    c["loss"]["spectral_ramp_iters"] = 1
    c["train"].update(ckpt_every=1, val_every=0, log_every=1, val_limit=2)
    init = tmp_path / "tiny_init.pth"
    torch.manual_seed(0)
    torch.save(build_generator(c).state_dict(), init)
    c["generator"]["init_checkpoint"] = str(init)
    c["generator"]["init_sha256"] = run_pilot.sha256(init)
    # synthetic validation set = copies of the synthetic train images (no real data involved)
    root = synth_root / "DIV2K"
    if not (root / "DIV2K_valid_HR").exists():
        shutil.copytree(root / "DIV2K_train_HR", root / "DIV2K_valid_HR")
        shutil.copytree(root / "DIV2K_train_LR_bicubic", root / "DIV2K_valid_LR_bicubic")
    return c


def args(run_dir, stage=1, arm="baseline", iters=4, resume=None, snapshot=None, limit=4):
    return types.SimpleNamespace(run_dir=str(run_dir), stage=stage, arm=arm, iters=iters, resume=resume,
                                 snapshot=snapshot, limit_images=limit)


def final_G(run_dir):
    return torch.load(os.path.join(run_dir, "final.pt"), weights_only=False)["trainer"]["G"]


# ----------------------------------------------------------------------------- M1
def test_resume_refuses_changed_identity(tiny, tmp_path):
    d = tmp_path / "s1"
    train_mod.train(args(d, iters=2), tiny)
    with pytest.raises(SystemExit, match="already holds results"):
        train_mod.train(args(d, iters=2), tiny)                      # fresh run into a used folder
    with pytest.raises(SystemExit, match="total_iters"):
        train_mod.train(args(d, iters=3, resume="auto"), tiny)
    with pytest.raises(SystemExit, match="limit_images"):
        train_mod.train(args(d, iters=2, resume="auto", limit=3), tiny)
    changed = json.loads(json.dumps(tiny))
    changed["loss"]["lambda_s"] = 0.01
    with pytest.raises(SystemExit, match="config_sha256"):
        train_mod.train(args(d, iters=2, resume="auto"), changed)
    ok = json.loads(json.dumps(tiny))
    ok["data"]["num_workers"] = 2                                    # operational: allowed
    ok["paths"]["runs_root"] = "/elsewhere"
    assert train_mod.config_hash(ok) == train_mod.config_hash(tiny)


def test_resume_is_exact(tiny, tmp_path):
    a, b = tmp_path / "straight", tmp_path / "resumed"
    train_mod.train(args(a, iters=4), tiny)
    # interrupted run: stop after 2 iterations by making iteration 3 fail, then resume
    import trainer as trainer_mod
    orig = trainer_mod.Trainer.train_step
    calls = {"n": 0}

    def flaky(self, *a_, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("simulated disconnect")
        return orig(self, *a_, **k)

    trainer_mod.Trainer.train_step = flaky
    try:
        with pytest.raises(KeyboardInterrupt):
            train_mod.train(args(b, iters=4), tiny)
    finally:
        trainer_mod.Trainer.train_step = orig
    assert not (b / "final.pt").exists()
    train_mod.train(args(b, iters=4, resume="auto"), tiny)
    ga, gb = final_G(a), final_G(b)
    assert all(torch.equal(ga[k], gb[k]) for k in ga)


# ----------------------------------------------------------------------------- M2
def test_interrupted_final_validation_is_redone(tiny, tmp_path, monkeypatch):
    tiny["train"]["val_every"] = 2
    seen = []

    def fake_validate(trainer, cfg, lpips_fn, limit):
        seen.append(len(seen))
        if state["fail"] and len(seen) == 2:       # the 2nd validation (at iteration 4 = final) dies
            raise KeyboardInterrupt("disconnect during validation")
        return {"psnr_y": 1.0, "lpips": 0.1, "rse_hf": 1.0, "num_images": 2, "val_seconds": 0.0}

    state = {"fail": True}
    monkeypatch.setattr(train_mod, "validate", fake_validate)
    monkeypatch.setattr("metrics.LPIPSMetric", lambda *a, **k: None)
    d = tmp_path / "s1"
    with pytest.raises(KeyboardInterrupt):
        train_mod.train(args(d, iters=4), tiny)
    assert not (d / "final.pt").exists()
    vals = [json.loads(x)["stage_iter"] for x in open(d / "val_log.jsonl")]
    assert vals == [2]
    state["fail"] = False
    train_mod.train(args(d, iters=4, resume="auto"), tiny)
    vals = [json.loads(x) for x in open(d / "val_log.jsonl")]
    assert [v["stage_iter"] for v in vals] == [2, 4] and vals[1]["redone_after_resume"] is True
    assert (d / "final.pt").exists()


# ----------------------------------------------------------------------------- M3
def test_stage2_snapshot_checks(tiny, tmp_path):
    s1 = tmp_path / "s1"
    train_mod.train(args(s1, iters=2), tiny)
    snap = str(s1 / "final.pt")
    with pytest.raises(RuntimeError, match="limit-images"):
        train_mod.train(args(tmp_path / "a", stage=2, arm="dual", iters=2, snapshot=snap, limit=3), tiny)
    unfinished = str(s1 / "checkpoints" / "iter_0000001.pt")
    with pytest.raises(RuntimeError, match="not finished"):
        train_mod.train(args(tmp_path / "b", stage=2, iters=2, snapshot=unfinished), tiny)
    other = json.loads(json.dumps(tiny))
    other["data"]["lr_crop"] = 24
    with pytest.raises(RuntimeError, match="data"):
        train_mod.train(args(tmp_path / "c", stage=2, iters=2, snapshot=snap), other)
    # a matching Stage-2 run works and records the snapshot hash; the ramp restarts at Stage-2 iter 0
    d = tmp_path / "ok"
    train_mod.train(args(d, stage=2, arm="spectral_loss", iters=2, snapshot=snap), tiny)
    fj = json.load(open(d / "final.json"))
    assert fj["run_identity"]["snapshot_sha256"] == run_pilot.sha256(snap)
    weights = [json.loads(x)["spectral_weight"] for x in open(d / "train_log.jsonl")]
    assert weights == [0.0, tiny["loss"]["lambda_fft"]]          # ramp_iters=1: 0 at iter 0, full after


# ----------------------------------------------------------------------------- M4 driver
def test_driver_plan_and_limits():
    from utils.runinfo import load_config
    cfg = load_config(os.path.join(REPO, "configs/default.yaml"))
    runs = run_pilot.plan_runs(cfg, "pilot")
    assert [r["name"] for r in runs] == ["s1", "s2_baseline", "s2_dual_lf0.002", "s2_dual_lf0.005",
                                         "s2_dual_lf0.02", "s2_spectral_loss_lfft0.01",
                                         "s2_spectral_loss_lfft0.1", "s2_spectral_loss_lfft1.0"]
    assert [r["iters"] for r in runs] == [2000] + [4000] * 7
    smoke = run_pilot.plan_runs(cfg, "smoke")
    assert sum(r["iters"] for r in smoke) == 20 and smoke[1]["arm"] == "dual"
    rec = run_pilot.plan_runs(cfg, "pilot", recovery=[0.02])[-1]
    assert rec["name"] == "s2_dual_lf0.02_recovery_lrdf2.5e-05" and "optim.lr_df=2.5e-05" in rec["sets"]
    run_pilot.check_extra_runs(cfg, ["dual:0.001", "dual:0.0005"], [0.02])
    with pytest.raises(SystemExit, match="more than 2"):
        run_pilot.check_extra_runs(cfg, ["dual:0.001", "dual:0.0005", "dual:0.05"], [])
    with pytest.raises(SystemExit, match="predefined"):
        run_pilot.check_extra_runs(cfg, ["spectral_loss:0.5"], [])
    with pytest.raises(SystemExit, match="no dual run"):
        run_pilot.check_extra_runs(cfg, [], [0.3])
    for r in runs + [rec]:                                       # YAML reads every override back exactly
        load_config(os.path.join(REPO, "configs/default.yaml"), r["sets"])


def test_driver_status(tmp_path):
    d = tmp_path / "r"
    assert run_pilot.run_status(d) == "new"
    d.mkdir()
    (d / "train_log.jsonl").write_text("{}\n")
    assert run_pilot.run_status(d) == "incomplete_no_checkpoint"
    (d / "checkpoints").mkdir()
    (d / "checkpoints" / "iter_0000001.pt").write_bytes(b"x")
    assert run_pilot.run_status(d) == "resume"
    (d / "final.pt").write_bytes(b"abc")
    (d / "final.json").write_text(json.dumps({"sha256": run_pilot.sha256(d / "final.pt")}))
    assert run_pilot.run_status(d) == "done"
    (d / "final.pt").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="does not match"):
        run_pilot.run_status(d)


@pytest.mark.slow
def test_driver_end_to_end_pilot_and_selection(tiny, tmp_path):
    """All 8 pilot runs (2 iterations each) through the real driver, a partial-run restart, then the
    selection script. Validation uses the synthetic copies only."""
    c = tiny
    c["pilot"].update(num_images=4, stage1_iters=2, stage2_iters=2)
    c["pilot"]["collapse"]["window_iters"] = 2
    c["train"]["val_every"] = 1
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(c))
    root = tmp_path / "runs"
    base = [sys.executable, os.path.join(REPO, "scripts/run_pilot.py"), "--mode", "pilot", "--runs-root",
            str(root), "--config", str(cfg_path), "--allow-dirty"]
    # a run that died before its first checkpoint is moved aside, not deleted
    (root / "pilot" / "s2_baseline").mkdir(parents=True)
    (root / "pilot" / "s2_baseline" / "train_log.jsonl").write_text("partial\n")
    subprocess.run(base, check=True, cwd=REPO)
    assert len(list((root / "pilot").glob("s2_baseline.incomplete_*"))) == 1
    out = subprocess.run(base, check=True, cwd=REPO, capture_output=True, text=True).stdout
    assert out.count("[skip  ]") == 8                                    # second call: all done
    sel_out = tmp_path / "sel"
    subprocess.run([sys.executable, os.path.join(REPO, "scripts/pilot_select.py"), "--runs-root", str(root),
                    "--config", str(cfg_path), "--out", str(sel_out)], check=True, cwd=REPO)
    rec = json.load(open(f"{sel_out}.json"))
    assert set(rec["runs"]) == {r["name"] for r in run_pilot.plan_runs(c, "pilot")}
    for arm in ("dual", "spectral_loss"):
        assert rec["selection"][arm]["selected"]["lambda"] in c["pilot"][f"{pilot_select.KEY[arm]}_grid"]
    assert all("collapse" in rec["runs"][n] for n in rec["runs"] if n.startswith("s2_dual"))


# ----------------------------------------------------------------------------- M5 selection rule
def cands(*rows):
    return [{"lambda": lam, "lpips": lp, "rse_hf": r} for lam, lp, r in rows]


def test_selection_inclusive_boundary_and_tie():
    base = 0.2
    # 0.205 is exactly on the boundary (qualifies); 0.2051 does not
    sel, rule, rows = pilot_select.select(cands((0.002, 0.205, 1.0), (0.005, 0.2051, 0.5), (0.02, 0.19, 1.2)),
                                          base, 0.005)
    assert sel["lambda"] == 0.002 and rule.startswith("lowest RSE_HF")
    assert [r["qualifies"] for r in rows] == [True, False, True]
    sel, _, _ = pilot_select.select(cands((0.02, 0.2, 1.0), (0.005, 0.2, 1.0)), base, 0.005)
    assert sel["lambda"] == 0.005                                         # exact tie -> smaller λ


def test_selection_fallback_lowest_lpips():
    sel, rule, _ = pilot_select.select(cands((0.002, 0.30, 1.0), (0.005, 0.25, 0.5), (0.02, 0.25, 0.1)),
                                       0.2, 0.005)
    assert rule.startswith("no run qualifies") and sel["lambda"] == 0.005  # tie on LPIPS -> smaller λ


def test_widening():
    grid, widen = [0.002, 0.005, 0.02], {"below": [0.001, 0.0005], "above": [0.05, 0.1]}
    assert pilot_select.widening(0.005, grid, grid, widen, 2) is None
    assert pilot_select.widening(0.002, grid, grid, widen, 2) == {"edge": "below", "next": 0.001}
    assert pilot_select.widening(0.02, grid, grid, widen, 2) == {"edge": "above", "next": 0.05}
    tried = sorted(grid + [0.001])
    assert pilot_select.widening(0.001, tried, grid, widen, 2)["next"] == 0.0005
    tried = sorted(grid + [0.001, 0.0005])
    w = pilot_select.widening(0.0005, tried, grid, widen, 2)
    assert w["next"] is None and "exhausted" in w["note"]


def collapse_run(loss, real, fake, prev, final, total=4000):
    log = [{"stage_iter": i, "d_f/loss": loss, "d_f/real_logit": real, "d_f/fake_logit": fake}
           for i in range(100, total + 1, 100)]
    return {"train_log": log, "total_iters": total, "prev_val": dict(prev, stage_iter=2000),
            "final_val": dict(final, stage_iter=total)}


def test_collapse_needs_all_three_conditions():
    c = {"window_iters": 1000, "max_df_loss": 0.05, "min_logit_gap": 4.0}
    better, worse = {"rse_hf": 1.0, "lpips": 0.2}, {"rse_hf": 1.1, "lpips": 0.2}
    assert pilot_select.collapse_check(collapse_run(0.01, 3, -3, better, worse), c)["collapsed"] is True
    assert pilot_select.collapse_check(collapse_run(0.01, 3, -3, worse, better), c)["collapsed"] is False
    assert pilot_select.collapse_check(collapse_run(0.2, 3, -3, better, worse), c)["collapsed"] is False
    assert pilot_select.collapse_check(collapse_run(0.01, 1, -1, better, worse), c)["collapsed"] is False
    r = collapse_run(0.01, 3, -3, better, worse)
    r["prev_val"] = None
    assert pilot_select.collapse_check(r, c)["collapsed"] is None
