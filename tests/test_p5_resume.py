"""Phase 5 rebuild, Stage 2: checkpoint and resume protection.

CPU only, tiny generator, synthetic images (never DIV2K test sets, never BSD100/Urban100).
Every test works on its own copy of the synthetic data with its own data/manifest.csv.
"""
import csv
import hashlib
import json
import os
import shutil
import types

import numpy as np
import pytest
import torch
from PIL import Image

import pilot.identity as ident_mod
import train as train_mod
import trainer as trainer_mod
from tests.conftest import REPO


# ----------------------------------------------------------------------------- set-up helpers
def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_manifest(root):
    rows = []
    for dp, _, fs in os.walk(os.path.join(root, "DIV2K")):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            rows.append({"path": os.path.relpath(p, root).replace(os.sep, "/"), "size": os.path.getsize(p),
                         "sha256": sha(p)})
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size", "sha256"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["path"]))


def set_manifest_row(root, rel, **values):
    path = os.path.join(root, "manifest.csv")
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        if r["path"] == rel:
            r.update({k: str(v) for k, v in values.items()})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size", "sha256"])
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def env(cfg, tmp_path, synth_root):
    """Private copy of the synthetic data (+ synthetic validation set + manifest) and a tiny config."""
    from models import build_generator
    root = tmp_path / "data"
    shutil.copytree(synth_root / "DIV2K", root / "DIV2K")
    shutil.copytree(root / "DIV2K/DIV2K_train_HR", root / "DIV2K/DIV2K_valid_HR")
    shutil.copytree(root / "DIV2K/DIV2K_train_LR_bicubic", root / "DIV2K/DIV2K_valid_LR_bicubic")
    write_manifest(root)
    c = cfg
    c["paths"]["data_root"] = str(root)
    c["paths"]["cache_root"] = str(tmp_path / "npy")
    c["generator"].update(nf=8, nb=1, gc=4)
    c["data"].update(effective_batch=2, microbatch=2, lr_crop=16, hr_crop=64)
    c["optim"]["amp"] = False
    stats = tmp_path / "spectral_stats.json"
    shutil.copy(os.path.join(REPO, "configs/spectral_stats.json"), stats)
    c["spectral_map"]["stats_file"] = str(stats)
    c["loss"]["spectral_ramp_iters"] = 1
    c["train"].update(ckpt_every=1, val_every=0, log_every=1, val_limit=2)
    init = tmp_path / "tiny_init.pth"
    torch.manual_seed(0)
    torch.save(build_generator(c).state_dict(), init)
    c["generator"]["init_checkpoint"] = str(init)
    c["generator"]["init_sha256"] = sha(init)
    return types.SimpleNamespace(cfg=c, root=root, tmp=tmp_path)


def args(run_dir, stage=1, arm="baseline", iters=4, resume=None, snapshot=None, limit=4):
    return types.SimpleNamespace(run_dir=str(run_dir), stage=stage, arm=arm, iters=iters, resume=resume,
                                 snapshot=snapshot, limit_images=limit)


class Disconnect(Exception):
    pass


def crash_at(monkeypatch, call_no):
    """Make the call_no-th training step raise (a simulated Colab disconnect)."""
    orig = trainer_mod.Trainer.train_step
    n = {"calls": 0}

    def step(self, *a, **k):
        n["calls"] += 1
        if n["calls"] == call_no:
            raise Disconnect("simulated disconnect")
        return orig(self, *a, **k)

    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)
    return lambda: monkeypatch.setattr(trainer_mod.Trainer, "train_step", orig)


def interrupted_run(env, monkeypatch, run_dir, **kw):
    """A 4-iteration run that stops after 2 finished iterations (checkpoints at 1 and 2)."""
    restore = crash_at(monkeypatch, 3)
    with pytest.raises(Disconnect):
        train_mod.train(args(run_dir, **kw), env.cfg)
    restore()
    assert not os.path.exists(os.path.join(run_dir, "final.pt"))
    return run_dir


def refused(env, run_dir, match, cfg=None, **kw):
    kw.setdefault("resume", "auto")
    with pytest.raises((SystemExit, ident_mod.IdentityError), match=match) as e:
        train_mod.train(args(run_dir, **kw), cfg or env.cfg)
    print(f"\nREFUSED [{type(e.value).__name__}]: {e.value}")     # shown with pytest -s (evidence)


def modify_png(path):
    """Change one pixel; same size on disk is not required, the CONTENT changes."""
    a = np.array(Image.open(path))
    a[0, 0, 0] ^= 1
    Image.fromarray(a).save(path)


# ----------------------------------------------------------------------------- identity contents
def test_every_checkpoint_stores_the_full_identity(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    for ck in sorted((d / "checkpoints").glob("iter_*.pt")):
        idt = torch.load(ck, weights_only=False)["run_identity"]
        assert set(idt) == {"version", "run", "config_sha256", "preprocessing_sha256", "model", "data", "code",
                            "snapshot_sha256"}
        assert set(idt["data"]["train_files"]) == {"0001", "0002", "0003", "0004"}      # limit 4
        assert all(len(v["hr"]) == 64 and len(v["lr"]) == 64 for v in idt["data"]["train_files"].values())
        assert set(idt["data"]["train_cache"]["0001"]) == {"0001_hr.npy", "0001_lr.npy"}
        assert idt["model"]["init_checkpoint_sha256"] == env.cfg["generator"]["init_sha256"]
        assert idt["model"]["vgg19_weights_sha256"] and idt["model"]["spectral_stats_sha256"]
        assert set(idt["code"]) == set(ident_mod.CODE_FILES)


# ----------------------------------------------------------------------------- resume works when nothing changed
def test_unchanged_resume_is_exact(env, monkeypatch):
    train_mod.train(args(env.tmp / "straight"), env.cfg)
    d = interrupted_run(env, monkeypatch, env.tmp / "resumed")
    train_mod.train(args(d, resume="auto"), env.cfg)
    a = torch.load(env.tmp / "straight/final.pt", weights_only=False)["trainer"]["G"]
    b = torch.load(d / "final.pt", weights_only=False)["trainer"]["G"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    fa, fb = (json.load(open(p / "final.json")) for p in (env.tmp / "straight", d))
    assert fa["run_identity_sha256"] == fb["run_identity_sha256"]


# ----------------------------------------------------------------------------- every component is checked
def _train_hr(env):
    return env.root / "DIV2K/DIV2K_train_HR/0002.png"


MUTATIONS = {
    # data: content changed and manifest re-written to match (so only the identity can catch it)
    "train HR image": (lambda e: (modify_png(_train_hr(e)), write_manifest(e.root)), r"data\.train_files\.0002\.hr"),
    "train LR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_train_LR_bicubic/X4/0003x4.png"),
                                  write_manifest(e.root)), r"data\.train_files\.0003\.lr"),
    "val HR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_valid_HR/0005.png"), write_manifest(e.root)),
                     r"data\.val_files\.0005\.hr"),
    "val LR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_valid_LR_bicubic/X4/0006x4.png"),
                                write_manifest(e.root)), r"data\.val_files\.0006\.lr"),
    "npy cache file": (lambda e: np.save(e.tmp / "npy/div2k_train/0001_lr.npy",
                                         np.load(e.tmp / "npy/div2k_train/0001_lr.npy") ^ 1),
                       r"data\.train_cache\.0001\.0001_lr\.npy"),
    "manifest row": (lambda e: set_manifest_row(e.root, "DIV2K/DIV2K_train_HR/0001.png", size=1),
                     r"manifest_rows_sha256"),
    # data changed WITHOUT updating the manifest: refused by the manifest check itself
    "image not matching manifest": (lambda e: modify_png(_train_hr(e)), r"!= manifest"),
    # model inputs
    "init checkpoint": (lambda e: torch.save({k: v + 1 for k, v in torch.load(
        e.cfg["generator"]["init_checkpoint"]).items()}, e.cfg["generator"]["init_checkpoint"]),
        r"model\.init_checkpoint_sha256"),
    "spectral statistics": (lambda e: open(e.cfg["spectral_map"]["stats_file"], "a").write("\n"),
                            r"model\.spectral_stats_sha256"),
}


@pytest.mark.parametrize("what", sorted(MUTATIONS))
def test_changed_input_refuses_resume(env, monkeypatch, what):
    if what.startswith("val"):
        env.cfg["train"]["val_every"] = 4                   # validation inputs are part of the run
        monkeypatch.setattr("metrics.LPIPSMetric", lambda *a, **k: None)
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    before = sorted(p.name for p in (d / "checkpoints").iterdir())
    mutate, match = MUTATIONS[what]
    mutate(env)
    refused(env, d, match)
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == before   # nothing written or removed
    assert not (d / "final.pt").exists()


CONFIG_CHANGES = {
    "architecture": ("generator", "res_scale", 0.1, r"config_sha256.*model\.arch_sha256"),
    "spectral D architecture": ("disc_spectral", "lrelu_slope", 0.1, r"model\.arch_sha256"),
    "preprocessing": ("data", "augment", False, r"preprocessing_sha256"),
    "loss weight": ("loss", "lambda_s", 0.01, r"config_sha256"),
    "learning rate": ("optim", "lr_ds", 2e-4, r"config_sha256"),
    "seed": (None, "seed", 1, r"preprocessing_sha256"),
}


@pytest.mark.parametrize("what", sorted(CONFIG_CHANGES))
def test_changed_config_refuses_resume(env, monkeypatch, what):
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    section, key, value, match = CONFIG_CHANGES[what]
    cfg = json.loads(json.dumps(env.cfg))
    (cfg[section] if section else cfg)[key] = value
    refused(env, d, match, cfg=cfg)


def test_operational_settings_may_change(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    cfg = json.loads(json.dumps(env.cfg))
    cfg["data"]["num_workers"] = 1
    cfg["paths"]["runs_root"] = "/elsewhere"
    train_mod.train(args(d, resume="auto"), cfg)
    assert (d / "final.pt").exists()


@pytest.mark.parametrize("change,match", [({"iters": 5}, r"run\.total_iters"), ({"limit": 3}, r"run\.limit_images")])
def test_changed_run_settings_refuse_resume(env, monkeypatch, change, match):
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    refused(env, d, match, **change)


@pytest.mark.parametrize("which", ["vgg19_weights_sha256", "lpips_alexnet_sha256"])
def test_changed_reference_weights_refuse_resume(env, monkeypatch, which):
    """The VGG / AlexNet files are shared read-only downloads, so their hash function is patched
    to report a different content; the comparison itself is the real one."""
    env.cfg["train"]["val_every"] = 4
    monkeypatch.setattr("metrics.LPIPSMetric", lambda *a, **k: None)
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    real = ident_mod.sha256_reference_file
    name = {"vgg19_weights_sha256": "vgg19", "lpips_alexnet_sha256": "alexnet"}[which]
    monkeypatch.setattr(ident_mod, "sha256_reference_file",
                        lambda p: "0" * 64 if name in os.path.basename(p) else real(p))
    refused(env, d, rf"model\.{which}")


def test_changed_lpips_linear_weights_refuse_resume(env, monkeypatch):
    import lpips
    env.cfg["train"]["val_every"] = 4
    monkeypatch.setattr("metrics.LPIPSMetric", lambda *a, **k: None)
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    fake_pkg = env.tmp / "fake_lpips"
    shutil.copytree(os.path.dirname(lpips.__file__), fake_pkg / "lpips")
    with open(fake_pkg / "lpips/weights/v0.1/alex.pth", "ab") as f:
        f.write(b"x")
    monkeypatch.setattr(lpips, "__file__", str(fake_pkg / "lpips/__init__.py"))
    refused(env, d, r"model\.lpips_linear_sha256")


def test_changed_source_code_refuses_resume(env, monkeypatch):
    code = env.tmp / "code"
    for f in ident_mod.CODE_FILES:
        os.makedirs(code / os.path.dirname(f), exist_ok=True)
        shutil.copy(os.path.join(REPO, f), code / f)
    monkeypatch.setattr(ident_mod, "REPO", str(code))
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    with open(code / "trainer.py", "a") as f:
        f.write("\n# changed\n")
    refused(env, d, r"code\.trainer\.py")


def test_stage2_snapshot_and_arm_are_part_of_the_identity(env, monkeypatch):
    s1 = env.tmp / "s1"
    train_mod.train(args(s1, iters=1), env.cfg)
    snap = str(s1 / "final.pt")
    d = interrupted_run(env, monkeypatch, env.tmp / "s2", stage=2, arm="dual", snapshot=snap)
    idt = torch.load(sorted((d / "checkpoints").glob("*.pt"))[-1], weights_only=False)["run_identity"]
    assert idt["snapshot_sha256"] == sha(snap) and idt["model"]["init_checkpoint_sha256"] is None
    refused(env, d, r"run\.arm", stage=2, arm="spectral_loss", snapshot=snap)
    with open(snap, "ab") as f:                     # snapshot file changed after the run started
        f.write(b"\0")
    refused(env, d, r"snapshot_sha256", stage=2, arm="dual", snapshot=snap)


# ----------------------------------------------------------------------------- never overwrite
def test_fresh_run_refuses_a_used_folder(env, monkeypatch):
    d = env.tmp / "used"
    d.mkdir()
    (d / "notes.txt").write_text("anything")
    with pytest.raises(SystemExit, match="already holds files"):
        train_mod.train(args(d), env.cfg)
    assert sorted(os.listdir(d)) == ["notes.txt"]
    d2 = interrupted_run(env, monkeypatch, env.tmp / "interrupted")
    with pytest.raises(SystemExit, match="already holds files"):
        train_mod.train(args(d2), env.cfg)           # forgot --resume: refused, not restarted


def test_resume_without_checkpoint_keeps_the_folder(env):
    d = env.tmp / "died_early"
    d.mkdir()
    (d / "train_log.jsonl").write_text('{"stage_iter": 0}\n')
    with pytest.raises(SystemExit, match="no checkpoint"):
        train_mod.train(args(d, resume="auto"), env.cfg)
    assert os.listdir(d) == ["train_log.jsonl"]


def test_finished_run_is_never_changed(env):
    d = env.tmp / "done"
    train_mod.train(args(d, iters=2), env.cfg)
    before = {p: (p.stat().st_mtime_ns, sha(p)) for p in d.rglob("*") if p.is_file()}
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert {p: (p.stat().st_mtime_ns, sha(p)) for p in d.rglob("*") if p.is_file()} == before
    with open(d / "final.pt", "ab") as f:
        f.write(b"\0")
    with pytest.raises(SystemExit, match="does not match final.json"):
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)


def test_checkpoints_are_written_atomically(env, monkeypatch):
    """Checkpoints go through utils.checkpoint.atomic_save (temp file + fsync + rename)."""
    import utils.checkpoint as ckm
    assert train_mod.atomic_save is ckm.atomic_save
    calls = []
    real_atomic = ckm.atomic_save

    def spy(obj, path):
        calls.append(os.path.basename(path))
        return real_atomic(obj, path)

    monkeypatch.setattr(ckm, "atomic_save", spy)
    monkeypatch.setattr(train_mod, "atomic_save", spy)
    train_mod.train(args(env.tmp / "r", iters=2), env.cfg)
    assert calls == ["iter_0000001.pt", "iter_0000002.pt", "final.pt"]
    assert not list((env.tmp / "r").rglob("*.tmp*"))


# ----------------------------------------------------------------------------- interrupted validation
@pytest.fixture
def fake_val(monkeypatch):
    state = {"fail_on_call": None, "calls": 0, "images": 2}

    def validate(trainer, cfg, lpips_fn, limit):
        state["calls"] += 1
        if state["calls"] == state["fail_on_call"]:
            raise Disconnect("disconnect during validation")
        return {"psnr_y": 1.0, "lpips": 0.1, "rse_hf": 1.0, "num_images": state["images"]}

    monkeypatch.setattr(train_mod, "validate", validate)
    monkeypatch.setattr("metrics.LPIPSMetric", lambda *a, **k: None)
    return state


def vals(d):
    return train_mod.read_jsonl(str(d / "val_log.jsonl"))


def test_interrupted_final_validation_is_run_again(env, fake_val):
    env.cfg["train"]["val_every"] = 2
    fake_val["fail_on_call"] = 2                        # 2nd validation = the final one, at iteration 4
    d = env.tmp / "r"
    with pytest.raises(Disconnect):
        train_mod.train(args(d), env.cfg)
    assert [v["stage_iter"] for v in vals(d)] == [2] and not (d / "final.pt").exists()
    fake_val["fail_on_call"] = None
    train_mod.train(args(d, resume="auto"), env.cfg)
    v = vals(d)
    assert [e["stage_iter"] for e in v] == [2, 4] and v[1]["redone_after_resume"] and v[1]["complete"]
    assert (d / "final.pt").exists()


def test_incomplete_validation_is_not_treated_as_done(env, fake_val):
    env.cfg["train"]["val_every"] = 2
    fake_val["images"] = 1                              # fewer images than expected (2)
    d = env.tmp / "r"
    with pytest.raises(RuntimeError, match="used 1 of 2 images"):
        train_mod.train(args(d), env.cfg)
    assert vals(d)[-1]["complete"] is False and not (d / "final.pt").exists()
    fake_val["images"] = 2
    train_mod.train(args(d, resume="auto"), env.cfg)
    v = vals(d)
    assert [(e["stage_iter"], e["complete"]) for e in v] == [(2, True), (4, True)]
    assert v[0].get("redone_after_resume") is True


def test_half_written_log_line_is_dropped_and_damaged_line_refused(env, fake_val, monkeypatch):
    env.cfg["train"]["val_every"] = 2
    d = interrupted_run(env, monkeypatch, env.tmp / "r")          # stopped after iteration 2 (+ its val)
    with open(d / "val_log.jsonl", "a") as f:
        f.write('{"stage_iter": 4, "comp')                         # crash in the middle of a write
    train_mod.train(args(d, resume="auto"), env.cfg)
    assert [e["stage_iter"] for e in vals(d)] == [2, 4]
    bad = env.tmp / "bad.jsonl"
    bad.write_text('{"a": 1}\n{broken\n{"a": 2}\n')
    with pytest.raises(RuntimeError, match="damaged line 2"):
        train_mod.read_jsonl(str(bad))
