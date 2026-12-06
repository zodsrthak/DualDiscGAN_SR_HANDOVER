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
import pilot.records as rec_mod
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
def env(cfg, tmp_path, synth_root, monkeypatch):
    """Private copy of the synthetic data (+ synthetic validation set + manifest) and a tiny config.
    Completed-run records go to a private folder (never into the repository's results/)."""
    from models import build_generator
    monkeypatch.setattr(rec_mod, "DEFAULT_DIR", str(tmp_path / "records"))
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
    c["train"].update(ckpt_every=1, val_every=0, log_every=1, val_limit=2, stage1_iters=2)
    init = tmp_path / "tiny_init.pth"
    torch.manual_seed(0)
    torch.save(build_generator(c).state_dict(), init)
    c["generator"]["init_checkpoint"] = str(init)
    c["generator"]["init_sha256"] = sha(init)
    return types.SimpleNamespace(cfg=c, root=root, tmp=tmp_path, records=tmp_path / "records")


def args(run_dir, stage=1, arm="baseline", iters=4, resume=None, snapshot=None, limit=4, run_id=None,
         records_dir=None, stage1_iters=None, mode="test", recovery=False):
    """stage1_iters=None: Stage 2 expects train.stage1_iters (2 in the env fixture).
    mode="test": the tiny CPU config is not an approved pilot config (Python API only; never an
    official records folder; tests/test_p5_enforcement.py covers the smoke / pilot gate)."""
    return types.SimpleNamespace(run_dir=str(run_dir), stage=stage, arm=arm, iters=iters, resume=resume,
                                 snapshot=snapshot, limit_images=limit, run_id=run_id, records_dir=records_dir,
                                 stage1_iters=stage1_iters, mode=mode, recovery=recovery)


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
                            "software", "snapshot_sha256", "report"}
        assert set(idt["software"]) == {"python", "torch", "torchvision", "numpy", "pillow", "lpips", "opencv",
                                        "cuda", "cudnn"}
        assert idt["software"]["torch"] == torch.__version__ and idt["report"]["device"] in ("cpu", "cuda")
        assert set(idt["data"]["train_files"]) == {"0001", "0002", "0003", "0004"}      # limit 4
        assert all(len(v["hr"]) == 64 and len(v["lr"]) == 64 for v in idt["data"]["train_files"].values())
        assert set(idt["data"]["train_cache"]["0001"]) == {"0001_hr.npy", "0001_lr.npy"}
        assert idt["model"]["init_checkpoint_sha256"] == env.cfg["generator"]["init_sha256"]
        assert idt["model"]["vgg19_weights_sha256"] and idt["model"]["spectral_stats_sha256"]
        assert set(idt["code"]) == set(ident_mod.code_files())


# ----------------------------------------------------------------------------- resume works when nothing changed
WALL_CLOCK = {"it_per_s"}          # the only log field allowed to differ (measured speed)


def _flat(x, p=""):
    if isinstance(x, dict):
        return {k2: v for k, v1 in x.items() for k2, v in _flat(v1, f"{p}.{k}").items()}
    if isinstance(x, (list, tuple)):
        return {k2: v for i, v1 in enumerate(x) for k2, v in _flat(v1, f"{p}[{i}]").items()}
    return {p: x}


def _equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return type(a) is type(b) and a == b


_ORIGINAL_TRAIN_STEP = trainer_mod.Trainer.train_step


def _spy_steps(monkeypatch, record, crash_on=None):
    """Record, for every training step: the exact input batch bytes and every optimizer's learning
    rate; optionally raise (simulated disconnect) at call number crash_on. Always wraps the ORIGINAL
    train_step, so installing it again replaces the previous spy instead of stacking on it."""
    orig = _ORIGINAL_TRAIN_STEP

    def step(self, lr_batch, hr_batch, *a, **k):
        if crash_on is not None and len(record) + 1 == crash_on:
            raise Disconnect("simulated disconnect")
        lrs = {n: [g["lr"] for g in o.param_groups] for n, o in
               (("g", self.opt_g), ("ds", self.opt_ds), ("df", self.opt_df)) if o is not None}
        record.append({"lr_batch": hashlib.sha256(lr_batch.numpy().tobytes()).hexdigest(),
                       "hr_batch": hashlib.sha256(hr_batch.numpy().tobytes()).hexdigest(),
                       "stage2_iter": k.get("stage2_iter"), "lrs": lrs})
        return orig(self, lr_batch, hr_batch, *a, **k)

    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)


@pytest.mark.parametrize("stage,arm", [(1, "baseline"), (2, "baseline"), (2, "spectral_loss"), (2, "dual")])
def test_interrupted_and_resumed_run_equals_uninterrupted_run(env, monkeypatch, stage, arm):
    """4 iterations straight vs. killed inside iteration 3 (checkpoint at 2) and resumed, after the
    global torch / numpy / Python RNGs were scrambled. CPU fp16 autocast is on so the GradScalers are
    real; real validation (LPIPS etc.) runs at iterations 2 and 4; Stage 2 crosses an LR milestone
    (50 % = iteration 2) right after the resume point. Compared: the complete trainer state (G, D_s,
    D_f, all optimizers incl. learning rates and moments, all GradScalers), the exact input batches
    and learning rates of every step, the training log (except wall-clock speed) and the validation log."""
    import random
    env.cfg["optim"].update(amp=True, amp_cpu=True)
    env.cfg["train"].update(ckpt_every=2, val_every=2)
    env.cfg["data"]["num_workers"] = 2
    snap = None
    if stage == 2:
        train_mod.train(args(env.tmp / "s1", iters=2), env.cfg)
        snap = str(env.tmp / "s1/final.pt")
    kw = dict(stage=stage, arm=arm, snapshot=snap)

    straight_steps = []
    _spy_steps(monkeypatch, straight_steps)
    train_mod.train(args(env.tmp / "straight", **kw), env.cfg)

    resumed_steps = []
    _spy_steps(monkeypatch, resumed_steps, crash_on=3)
    d = env.tmp / "resumed"
    with pytest.raises(Disconnect):
        train_mod.train(args(d, **kw), env.cfg)
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == ["iter_0000002.pt"]
    torch.manual_seed(987654)
    np.random.seed(4321)
    random.seed(77)
    _spy_steps(monkeypatch, resumed_steps)                  # keeps appending to the same list
    train_mod.train(args(d, resume="auto", **kw), env.cfg)

    # data order and learning rates, step by step
    assert len(straight_steps) == len(resumed_steps) == 4
    assert resumed_steps == straight_steps
    if stage == 2:
        factors = [s["lrs"]["g"][0] / env.cfg["optim"]["lr_g"] for s in straight_steps]
        assert factors == [1.0, 1.0, 0.5, 0.25]             # milestones at 2 and 3 of 4
        assert set(straight_steps[0]["lrs"]) == ({"g", "ds", "df"} if arm == "dual" else {"g", "ds"})

    # complete trainer state
    a = _flat(torch.load(env.tmp / "straight/final.pt", weights_only=False)["trainer"])
    b = _flat(torch.load(d / "final.pt", weights_only=False)["trainer"])
    assert set(a) == set(b)
    assert [k for k in a if not _equal(a[k], b[k])] == []
    groups = {k.split(".")[1] for k in a}
    want = {"G", "D_s", "opt_g", "opt_ds", "scaler_g", "scaler_ds"} | (
        {"D_f", "opt_df", "scaler_df"} if arm == "dual" else set())
    assert want <= groups and ("D_f" in groups) == (arm == "dual")
    for sc in [g for g in want if g.startswith("scaler")]:
        assert a[f".{sc}.scale"] > 0 and f".{sc}._growth_tracker" in a     # scaler enabled and compared
    assert any(k.startswith(".opt_g.state.") and k.endswith(".exp_avg") for k in a)

    # logs
    def strip(entries):
        return [{k: v for k, v in e.items() if k not in WALL_CLOCK} for e in entries]
    la, lb = (train_mod.read_jsonl(str(p / "train_log.jsonl")) for p in (env.tmp / "straight", d))
    assert len(la) == 4 and strip(la) == strip(lb)
    va, vb = (train_mod.read_jsonl(str(p / "val_log.jsonl")) for p in (env.tmp / "straight", d))
    # the validation of 2 ran after checkpoint 2, so it was not covered by that checkpoint's log hash:
    # the resume archived it byte for byte and ran it again on the checkpoint weights (Stage 5).
    # The rerun gives exactly the same values; only its redone_after_resume flag differs.
    archived = train_mod.read_jsonl(str(d / "val_log.after_iter_2.0.jsonl"))
    assert archived == va[:1]                                   # the original entry equals the straight run's
    assert [v["stage_iter"] for v in va] == [2, 4] and vb[0].pop("redone_after_resume") is True
    assert va == vb
    # final.pt: identical VALUES (also checked with the train.py helper) and identity; NOT identical
    # bytes: pickle shares repeated strings (e.g. the optimizers' 'lr' keys) only within one save, so a
    # state loaded from a checkpoint serialises to different bytes (verified with pickletools)
    pa, pb = (torch.load(p / "final.pt", weights_only=False) for p in (env.tmp / "straight", d))
    ea, eb = pa.pop("evidence"), pb.pop("evidence")
    assert train_mod.same_values(pa, pb)
    # evidence: identical except the run ID, the log bytes (train log: wall-clock it_per_s; val log: the
    # redone_after_resume flag of the rerun validation of 2) and that flag in the validations;
    # iterations, λ, learning rates, hashes and every validation value are identical
    assert {k for k in set(ea) | set(eb) if ea.get(k) != eb.get(k)} == {"run_id", "logs", "validations"}
    assert ea["logs"]["train_log"]["entries"] == eb["logs"]["train_log"]["entries"] == 4
    assert ea["logs"]["val_log"]["entries"] == eb["logs"]["val_log"]["entries"] == 2
    assert eb["validations"]["2"].pop("redone_after_resume") is True
    assert list(ea["validations"]) == ["2", "4"] and ea["validations"] == eb["validations"]
    fa, fb = (json.load(open(p / "final.json")) for p in (env.tmp / "straight", d))
    assert fa["run_identity_sha256"] == fb["run_identity_sha256"]


# ----------------------------------------------------------------------------- every component is checked
def _train_hr(env):
    return env.root / "DIV2K/DIV2K_train_HR/0002.png"


def _rebuild_cache(e, name):
    """Remove the npy cache files of one image: they are rebuilt from the (changed) PNGs, so the cache
    is consistent with the changed data (a stale cache is refused by train.verify_cache instead)."""
    for k in ("hr", "lr"):
        os.remove(e.tmp / "npy/div2k_train" / f"{name}_{k}.npy")


MUTATIONS = {
    # data: content changed consistently (image, manifest and the npy cache rebuilt from it), so only
    # the identity can catch it
    "train HR image": (lambda e: (modify_png(_train_hr(e)), write_manifest(e.root), _rebuild_cache(e, "0002")),
                       r"data\.train_cache\.0002\.0002_hr\.npy.*data\.train_files\.0002\.hr"),
    "train LR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_train_LR_bicubic/X4/0003x4.png"),
                                  write_manifest(e.root), _rebuild_cache(e, "0003")),
                       r"data\.train_files\.0003\.lr"),
    "val HR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_valid_HR/0005.png"), write_manifest(e.root)),
                     r"data\.val_files\.0005\.hr"),
    "val LR image": (lambda e: (modify_png(e.root / "DIV2K/DIV2K_valid_LR_bicubic/X4/0006x4.png"),
                                write_manifest(e.root)), r"data\.val_files\.0006\.lr"),
    "npy cache file": (lambda e: np.save(e.tmp / "npy/div2k_train/0001_lr.npy",
                                         np.load(e.tmp / "npy/div2k_train/0001_lr.npy") ^ 1),
                       # since Stage 4 refused by the cache content check (train.verify_cache) before the
                       # identity compare; the identity's cache comparison is covered by "train HR image"
                       r"do not hold the decoded training image: data\.train_cache\.0001\.0001_lr\.npy"),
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


EXPECTED_CODE_GRAPH = ["data.py", "evaluate.py", "losses.py", "metrics.py", "models.py", "pilot/__init__.py",
                       "pilot/config.py", "pilot/evidence.py", "pilot/identity.py", "pilot/records.py",
                       "pilot/snapshot.py", "train.py", "trainer.py", "utils/__init__.py",
                       "utils/checkpoint.py", "utils/color.py", "utils/imresize.py", "utils/pretrained.py",
                       "utils/runinfo.py", "utils/runrecord.py", "utils/seed.py"]


def test_code_identity_is_the_complete_import_graph():
    """Audit: the hashed files are exactly the repository files train.py can import. A new import
    changes this list and fails here, so the audit is repeated whenever the graph changes."""
    assert ident_mod.code_files() == EXPECTED_CODE_GRAPH
    assert "pilot/config.py" in ident_mod.code_files()               # Stage 4: train.py enforces it
    assert "pilot/evidence.py" in ident_mod.code_files()             # Stage 5: evidence capture
    for f in ("scripts/stage_data.sh", "scripts/protect_data.py"):   # outside the graph (documented)
        assert f not in ident_mod.code_files()


def test_code_graph_follows_imports_inside_functions(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/__init__.py").write_text("")
    (tmp_path / "pkg/deep.py").write_text("x = 1\n")
    (tmp_path / "helper.py").write_text("def f():\n    from pkg.deep import x\n    return x\n")
    (tmp_path / "entry.py").write_text("import os\nimport helper\n")
    assert ident_mod.code_files(str(tmp_path), "entry.py") == ["entry.py", "helper.py", "pkg/__init__.py",
                                                                "pkg/deep.py"]


@pytest.mark.parametrize("changed", ["trainer.py", "utils/imresize.py", "utils/runinfo.py", "pilot/records.py",
                                     "utils/__init__.py"])
def test_changed_source_code_refuses_resume(env, monkeypatch, changed):
    code = env.tmp / "code"
    for f in ident_mod.code_files():
        os.makedirs(code / os.path.dirname(f), exist_ok=True)
        shutil.copy(os.path.join(REPO, f), code / f)
    monkeypatch.setattr(ident_mod, "REPO", str(code))
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    with open(code / changed, "a") as f:
        f.write("\n# changed\n")
    refused(env, d, "code\\." + changed.replace(".", "\\."))


SOFTWARE = {   # identity key -> (object, attribute) the version is read from
    "python": ("platform", "python_version"),
    "torch": ("torch", "__version__"),
    "torchvision": ("torchvision", "__version__"),
    "numpy": ("numpy", "__version__"),
    "pillow": ("PIL", "__version__"),
    "lpips": ("pilot.identity", "_dist_version"),
    "opencv": ("cv2", "__version__"),
    "cuda": ("torch.version", "cuda"),
    "cudnn": ("torch.backends.cudnn", "version"),
}


@pytest.mark.parametrize("what", sorted(SOFTWARE))
def test_changed_software_version_refuses_resume(env, monkeypatch, what):
    import importlib
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    mod, attr = SOFTWARE[what]
    obj = importlib.import_module(mod)
    old = getattr(obj, attr)
    fake = (lambda *a, **k: "0.0-other") if callable(old) else "0.0-other"
    monkeypatch.setattr(obj, attr, fake)
    refused(env, d, rf"software\.{what}\b")


def test_different_gpu_model_does_not_refuse_resume(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    first = torch.load(d / "checkpoints/iter_0000002.pt", weights_only=False)["run_identity"]
    monkeypatch.setattr(ident_mod, "_gpu_name", lambda: "Some Other GPU")
    train_mod.train(args(d, resume="auto"), env.cfg)
    final = torch.load(d / "final.pt", weights_only=False)["run_identity"]
    assert final["report"]["gpu_name"] == "Some Other GPU" != first["report"]["gpu_name"]
    assert ident_mod.identity_sha256(final) == ident_mod.identity_sha256(first)
    assert json.load(open(d / "final.json"))["run_identity_sha256"] == ident_mod.identity_sha256(first)


def test_stage2_snapshot_and_arm_are_part_of_the_identity(env, monkeypatch):
    s1 = env.tmp / "s1"
    train_mod.train(args(s1, iters=2), env.cfg)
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
    with pytest.raises(SystemExit, match=r"failed verification.*\n.*final\.pt SHA-256 .* != final\.json"):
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


# ----------------------------------------------------------------------------- completed-run records
def finished(env, name="done", **kw):
    d = env.tmp / name
    train_mod.train(args(d, iters=2, **kw), env.cfg)
    return d


def test_completed_run_record_is_written_outside_the_run_folder(env):
    import subprocess
    d = finished(env)
    rec_file = env.records / "done.json"
    assert rec_file.exists() and not list(d.rglob("done.json"))
    rec = json.load(open(rec_file))
    fj = json.load(open(d / "final.json"))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    assert rec["run_id"] == "done" and rec["stage"] == 1 and rec["arm"] == "baseline" and rec["total_iters"] == 2
    assert rec["status"] == "complete"
    assert rec["final_pt_sha256"] == sha(d / "final.pt") == fj["sha256"]
    assert rec["run_identity_sha256"] == fj["run_identity_sha256"] == ident_mod.identity_sha256(
        torch.load(d / "final.pt", weights_only=False)["run_identity"])
    assert rec["git_commit"] == head and isinstance(rec["git_tracked_files_modified"], bool)
    assert fj["completed_run_record"] == str(rec_file)
    assert not list(env.records.glob("*.tmp"))


def test_records_folder_inside_run_folder_is_refused(env):
    d = env.tmp / "r"
    with pytest.raises(SystemExit, match="must not be inside the run folder"):
        train_mod.train(args(d, records_dir=str(d / "records")), env.cfg)
    with pytest.raises(SystemExit, match="must not be inside the records folder"):
        train_mod.train(args(env.records / "r"), env.cfg)
    with pytest.raises(SystemExit, match="run id"):
        train_mod.train(args(d, run_id="../escape"), env.cfg)
    assert not d.exists()


def test_existing_record_blocks_a_fresh_run_with_the_same_run_id(env):
    finished(env)
    before = sha(env.records / "done.json")
    with pytest.raises(SystemExit, match="already has a completed-run record"):
        train_mod.train(args(env.tmp / "elsewhere", run_id="done"), env.cfg)
    assert sha(env.records / "done.json") == before and not (env.tmp / "elsewhere").exists()


def test_existing_different_record_is_never_overwritten(env, monkeypatch):
    """A record for this run ID appears while the run is interrupted (e.g. a second run with the
    same ID finished elsewhere): finishing this run refuses, keeps the record and writes no final.json."""
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    env.records.mkdir()
    other = {"run_id": "run", "stage": 1, "arm": "baseline", "total_iters": 4, "status": "complete",
             "final_pt_sha256": "1" * 64, "run_identity_sha256": "2" * 64}
    (env.records / "run.json").write_text(json.dumps(other))
    before = sha(env.records / "run.json")
    with pytest.raises(SystemExit, match=r"(?s)different completed-run record already exists.*NOT overwritten"
                                         r".*final_pt_sha256.*final\.json was NOT written"):
        train_mod.train(args(d, resume="auto"), env.cfg)
    assert sha(env.records / "run.json") == before and not (d / "final.json").exists()


def test_crash_between_record_and_final_json_resumes_cleanly(env, monkeypatch):
    """The record is written before final.json. If the process dies in between, --resume reloads the
    last checkpoint, keeps the recorded final.pt (its hash matches the record and its values equal the
    resumed state), accepts the identical record and writes final.json."""
    real = train_mod.write_json_atomic

    def die(path, obj):
        if os.path.basename(path) == "final.json":
            raise Disconnect("died before final.json")
        return real(path, obj)

    monkeypatch.setattr(train_mod, "write_json_atomic", die)
    d = env.tmp / "r"
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=2), env.cfg)
    rec_before = sha(env.records / "r.json")
    pt_before = sha(d / "final.pt")
    monkeypatch.setattr(train_mod, "write_json_atomic", real)
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert sha(env.records / "r.json") == rec_before and sha(d / "final.pt") == pt_before
    assert json.load(open(d / "final.json"))["sha256"] == pt_before


def test_same_values_helper():
    a = {"x": torch.arange(3.), "y": [1, "lr"], "z": {"k": 1.0}}
    assert train_mod.same_values(a, {"x": torch.arange(3.), "y": [1, "lr"], "z": {"k": 1.0}})
    assert not train_mod.same_values(a, {"x": torch.arange(3.) + 1, "y": [1, "lr"], "z": {"k": 1.0}})
    assert not train_mod.same_values(a, {"x": torch.arange(3).float().half(), "y": [1, "lr"], "z": {"k": 1.0}})
    assert not train_mod.same_values(a, {"x": torch.arange(3.), "y": [1, "lr"], "z": {"k": 1}})
    assert not train_mod.same_values(a, {"y": [1, "lr"], "x": torch.arange(3.), "z": {"k": 1.0}})


def test_crash_after_record_with_a_different_final_pt_is_refused(env, monkeypatch):
    """Same crash, but final.pt was replaced meanwhile: the record no longer matches, so the run is
    NOT finished silently: a new final.pt is written, the record refuses it, final.json is not written."""
    real = train_mod.write_json_atomic
    monkeypatch.setattr(train_mod, "write_json_atomic", lambda p, o: (_ for _ in ()).throw(Disconnect("x"))
                        if os.path.basename(p) == "final.json" else real(p, o))
    d = env.tmp / "r"
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=2), env.cfg)
    monkeypatch.setattr(train_mod, "write_json_atomic", real)
    with open(d / "final.pt", "ab") as f:
        f.write(b"\0")
    rec_before = sha(env.records / "r.json")
    with pytest.raises(SystemExit, match=r"(?s)different completed-run record.*final\.json was NOT written"):
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert sha(env.records / "r.json") == rec_before and not (d / "final.json").exists()


def _tamper_final_consistently(d):
    ck = torch.load(d / "final.pt", weights_only=False)
    ck["trainer"]["G"] = {k: v + 1 for k, v in ck["trainer"]["G"].items()}
    torch.save(ck, d / "final.pt")
    fj = json.load(open(d / "final.json"))
    fj["sha256"] = sha(d / "final.pt")
    (d / "final.json").write_text(json.dumps(fj))


FINISHED_TAMPER = {
    "final.pt and final.json changed together": (
        lambda e, d: _tamper_final_consistently(d), r"record final_pt_sha256"),
    "record missing": (lambda e, d: os.remove(e.records / "done.json"), r"no completed-run record"),
    "record final.pt hash changed": (
        lambda e, d: (e.records / "done.json").write_text(json.dumps(
            dict(json.load(open(e.records / "done.json")), final_pt_sha256="0" * 64))), r"record final_pt_sha256"),
    "record identity hash changed": (
        lambda e, d: (e.records / "done.json").write_text(json.dumps(
            dict(json.load(open(e.records / "done.json")), run_identity_sha256="0" * 64))),
        r"record run_identity_sha256.*\n.*identity stored in final\.pt"),
    # final.pt + final.json changed, record unchanged: refused on the hash, final.pt is NOT loaded
    "identity inside final.pt changed (final.json updated)": (
        lambda e, d: _swap_stored_identity(e, d),
        r"(?s)record final_pt_sha256.*final\.pt was not loaded: there is no matching record, or its hash does not match"),
    # record's final.pt hash forged too: the (restricted) load happens and the identity check fires
    "identity inside final.pt changed (final.json and record final.pt hash updated)": (
        lambda e, d: _swap_stored_identity(e, d, forge_record_hash=True), r"identity stored in final\.pt .* != record"),
    "current inputs changed": (
        lambda e, d: open(e.cfg["spectral_map"]["stats_file"], "a").write("\n"),
        r"current inputs differ .*model\.spectral_stats_sha256"),
}


def _swap_stored_identity(env, d, forge_record_hash=False):
    """Change the identity stored in final.pt and update final.json to match (and, with
    forge_record_hash, the record's final.pt hash); the record still holds the original identity hash."""
    ck = torch.load(d / "final.pt", weights_only=False)
    ck["run_identity"]["run"]["limit_images"] = 3
    torch.save(ck, d / "final.pt")
    fj = json.load(open(d / "final.json"))
    fj["sha256"] = sha(d / "final.pt")
    (d / "final.json").write_text(json.dumps(fj))
    if forge_record_hash:
        rec = env.records / "done.json"
        rec.write_text(json.dumps(dict(json.load(open(rec)), final_pt_sha256=fj["sha256"])))


@pytest.mark.parametrize("what", sorted(FINISHED_TAMPER))
def test_finished_run_verification_detects(env, what):
    d = finished(env)
    tamper, match = FINISHED_TAMPER[what]
    tamper(env, d)
    files = {p: sha(p) for p in list(d.rglob("*")) + list(env.records.glob("*")) if p.is_file()}
    with pytest.raises(SystemExit, match=match) as e:
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    print(f"\nREFUSED [{what}]: {e.value}")
    assert {p: sha(p) for p in list(d.rglob("*")) + list(env.records.glob("*")) if p.is_file()} == files


@pytest.mark.parametrize("how", ["exception before the record is linked", "killed, leaving a temp file"])
def test_interruption_during_record_creation_recovers(env, monkeypatch, how):
    """Interrupted while the completed-run record is being created: there is either no record or a
    complete one, never a partial one; --resume finishes the run and writes a valid record."""
    d = env.tmp / "r"
    if how.startswith("exception"):
        monkeypatch.setattr(rec_mod.os, "link", lambda *a: (_ for _ in ()).throw(Disconnect("died in link")))
        with pytest.raises(Disconnect):
            train_mod.train(args(d, iters=2), env.cfg)
        monkeypatch.undo()
        monkeypatch.setattr(rec_mod, "DEFAULT_DIR", str(env.records))
        assert not list(env.records.glob("*.tmp"))              # cleaned up by the finally clause
    else:
        # a hard kill after the temp file was written but before the link: simulate its leftovers
        monkeypatch.setattr(rec_mod, "write_record", lambda *a: (_ for _ in ()).throw(Disconnect("killed")))
        with pytest.raises(Disconnect):
            train_mod.train(args(d, iters=2), env.cfg)
        monkeypatch.undo()
        monkeypatch.setattr(rec_mod, "DEFAULT_DIR", str(env.records))
        env.records.mkdir(exist_ok=True)
        (env.records / "r.json.99999.tmp").write_text('{"run_id": "r", "final_pt_sha')   # torn temp file
    assert not (env.records / "r.json").exists() and not (d / "final.json").exists()
    assert (d / "final.pt").exists()                            # written, but not yet recorded
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    rec = json.load(open(env.records / "r.json"))
    fj = json.load(open(d / "final.json"))
    assert rec["final_pt_sha256"] == fj["sha256"] == sha(d / "final.pt")
    assert rec["run_identity_sha256"] == fj["run_identity_sha256"]
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)    # and it now verifies as finished


@pytest.mark.parametrize("content", ['{"run_id": "done", "final_pt', "[1, 2]", ""])
def test_unreadable_record_is_refused_never_replaced(env, content):
    d = finished(env)
    (env.records / "done.json").write_text(content)
    before = sha(env.records / "done.json")
    with pytest.raises(SystemExit, match=r"record .*done\.json is (unreadable|not a JSON object).*NOT changed"):
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)            # finished-run check
    with pytest.raises(SystemExit, match=r"NOT changed"):
        train_mod.train(args(env.tmp / "other", iters=2, run_id="done"), env.cfg)   # fresh run, same id
    assert sha(env.records / "done.json") == before and not (env.tmp / "other").exists()
