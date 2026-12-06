"""Phase 5 rebuild, Stage 3 follow-up: restricted checkpoint loading and mid-run data integrity.

CPU only, tiny generator, synthetic images (never BSD100/Urban100). Uses the Stage-2 fixtures
(private copy of the synthetic data, private completed-run records folder).
"""
import glob
import json
import os
import stat

import pytest
import torch

import train as train_mod
import trainer as trainer_mod
from tests.test_p5_resume import args, env, interrupted_run, sha  # noqa: F401 (env = fixture)
from utils.checkpoint import CheckpointLoadError, load_checkpoint


# ----------------------------------------------------------------------------- helpers
class Payload:
    """Unpickling this calls open(marker, 'w'): proof of code execution if it ever happens."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def payload_file(path, marker):
    torch.save({"stage_iter": 2, "trainer": {"stage": 1}, "x": Payload(str(marker))}, str(path))


def overwrite(path, data):
    """Change a file in place (made writable first: a root process, as on Colab, could anyway)."""
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    with open(path, "r+b") as f:
        f.write(data)


def flip_last_byte(path):
    with open(path, "rb") as f:
        b = f.read()
    overwrite(path, b[:-1] + bytes([b[-1] ^ 0xFF]))
    return b


def restore(path, original):
    overwrite(path, original)


def append_byte(path):
    """Change an image file without making it undecodable (data after the PNG end is ignored)."""
    with open(path, "rb") as f:
        b = f.read()
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    with open(path, "ab") as f:
        f.write(b"\0")
    return b


def restore_image(path, original):
    with open(path, "wb") as f:
        f.write(original)


def at_step(monkeypatch, call_no, action):
    """Run action() just before the call_no-th training step."""
    orig = trainer_mod.Trainer.train_step
    n = {"calls": 0}

    def step(self, *a, **k):
        n["calls"] += 1
        if n["calls"] == call_no:
            action()
        return orig(self, *a, **k)
    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)
    return lambda: monkeypatch.setattr(trainer_mod.Trainer, "train_step", orig)


def cache_file(env):
    return sorted(glob.glob(str(env.tmp / "npy" / "**" / "*_lr.npy"), recursive=True))[0]


def train_image(env):
    return sorted(glob.glob(str(env.root / "DIV2K/DIV2K_train_HR/*.png")))[0]


def ckpts(d):
    return sorted(os.path.basename(p) for p in glob.glob(str(d / "checkpoints" / "iter_*.pt")))


def nothing_completed(env, d, name):
    assert not (d / "final.pt").exists() and not (d / "final.json").exists()
    assert not (env.records / f"{name}.json").exists()


# ============================================================================= restricted loading
def test_payload_is_real_and_never_runs_through_load_checkpoint(env):
    """Control: an unrestricted torch.load DOES run the payload; load_checkpoint never does."""
    control, marker = env.tmp / "CONTROL_EXECUTED", env.tmp / "PAYLOAD_EXECUTED"
    payload_file(env.tmp / "control.pt", control)
    torch.load(env.tmp / "control.pt", weights_only=False)
    assert control.exists()                                         # the payload is real
    payload_file(env.tmp / "p.pt", marker)
    with pytest.raises(CheckpointLoadError, match="cannot be loaded as a plain checkpoint"):
        load_checkpoint(str(env.tmp / "p.pt"))
    assert not marker.exists()


def test_every_checkpoint_a_run_writes_loads_restricted(env):
    d = env.tmp / "run"
    train_mod.train(args(d, iters=2), env.cfg)
    for p in glob.glob(str(d / "checkpoints" / "iter_*.pt")) + [str(d / "final.pt")]:
        assert load_checkpoint(p)["trainer"]["stage"] == 1
    dc = env.tmp / "datacheck"                                      # Phase-1 data-check checkpoints
    train_mod.data_check(env.cfg, str(dc), 2, None, 4)
    assert load_checkpoint(glob.glob(str(dc / "checkpoints" / "iter_*.pt"))[0])["iteration"] == 2


def test_payload_resume_checkpoint_is_refused(env, monkeypatch):
    marker = env.tmp / "PAYLOAD_EXECUTED"
    d = interrupted_run(env, monkeypatch, env.tmp / "run")
    payload_file(d / "checkpoints" / "iter_0000002.pt", marker)
    with pytest.raises(SystemExit, match="cannot be loaded as a plain checkpoint") as e:
        train_mod.train(args(d, resume="auto"), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not marker.exists()
    nothing_completed(env, d, "run")


def test_payload_data_check_checkpoint_is_refused(env):
    marker = env.tmp / "PAYLOAD_EXECUTED"
    d = env.tmp / "datacheck"
    os.makedirs(d / "checkpoints")
    payload_file(d / "checkpoints" / "iter_0000001.pt", marker)
    with pytest.raises(CheckpointLoadError):
        train_mod.data_check(env.cfg, str(d), 2, "auto", 4)
    assert not marker.exists()


def test_payload_final_pt_of_a_finished_run_is_not_loaded(env):
    """final.pt replaced: its hash no longer matches, so it is not even loaded."""
    marker = env.tmp / "PAYLOAD_EXECUTED"
    d = env.tmp / "run"
    train_mod.train(args(d, iters=2), env.cfg)
    payload_file(d / "final.pt", marker)
    with pytest.raises(SystemExit, match="final.pt was not loaded: there is no matching record, or its hash does not match") as e:
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not marker.exists()


def test_forged_payload_final_pt_matching_final_json_and_record_never_runs(env):
    """Even with final.json and the record forged to its hash, the payload is not executed."""
    marker = env.tmp / "PAYLOAD_EXECUTED"
    d = env.tmp / "run"
    train_mod.train(args(d, iters=2), env.cfg)
    payload_file(d / "final.pt", marker)
    h = sha(d / "final.pt")
    for p, key in ((d / "final.json", "sha256"), (env.records / "run.json", "final_pt_sha256")):
        j = json.load(open(p))
        j[key] = h
        open(p, "w").write(json.dumps(j))
    with pytest.raises(SystemExit, match="cannot be loaded as a plain checkpoint") as e:
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    print(f"\nREFUSED: {e.value}")
    assert not marker.exists()


def test_forged_payload_final_pt_in_the_crash_window_never_runs(env):
    """Died after the record, before final.json (keep-final path), with final.pt and the record
    forged to a payload: --resume refuses and the payload is not executed."""
    marker = env.tmp / "PAYLOAD_EXECUTED"
    d = env.tmp / "run"
    train_mod.train(args(d, iters=2), env.cfg)
    os.remove(d / "final.json")
    payload_file(d / "final.pt", marker)
    rec = json.load(open(env.records / "run.json"))
    rec["final_pt_sha256"] = sha(d / "final.pt")
    open(env.records / "run.json", "w").write(json.dumps(rec))
    with pytest.raises(SystemExit, match="cannot be loaded as a plain checkpoint"):
        train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert not marker.exists() and not (d / "final.json").exists()


def test_evaluation_never_runs_a_payload_and_still_loads_real_weights(env):
    from evaluate import Upscaler
    marker = env.tmp / "PAYLOAD_EXECUTED"
    payload_file(env.tmp / "p.pt", marker)
    with pytest.raises(CheckpointLoadError):
        Upscaler("rrdb", env.cfg, ckpt=str(env.tmp / "p.pt"))
    assert not marker.exists()
    up = Upscaler("rrdb", env.cfg, ckpt=env.cfg["generator"]["init_checkpoint"])   # a plain state dict
    assert sum(p.numel() for p in up.g.parameters()) > 0


# ============================================================================= mid-run data integrity
def test_cache_change_stops_the_run_before_the_next_checkpoint(env, monkeypatch):
    d = env.tmp / "run"
    state = {}

    def change():
        state["f"] = cache_file(env)
        state["orig"] = flip_last_byte(state["f"])
    undo = at_step(monkeypatch, 2, change)          # during iteration 2 (checkpoint 1 already saved)
    with pytest.raises(SystemExit, match=r"training inputs changed during the run \(before the checkpoint "
                                         r"at stage iteration 2\).*data\.train_cache") as e:
        train_mod.train(args(d, iters=4), env.cfg)
    print(f"\nSTOPPED: {e.value}")
    assert ckpts(d) == ["iter_0000001.pt"]
    nothing_completed(env, d, "run")
    # restored data: --resume continues from checkpoint 1 and completes
    undo()
    restore(state["f"], state["orig"])
    train_mod.train(args(d, iters=4, resume="auto"), env.cfg)
    assert (d / "final.json").exists() and (env.records / "run.json").exists()


def test_changed_data_blocks_resume_until_restored(env, monkeypatch):
    d = env.tmp / "run"
    state = {}
    undo = at_step(monkeypatch, 2, lambda: state.update(f=cache_file(env), orig=flip_last_byte(cache_file(env))))
    with pytest.raises(SystemExit, match="training inputs changed"):
        train_mod.train(args(d, iters=4), env.cfg)
    undo()
    # still changed: resume refused (since Stage 4 by the cache content check, before the identity compare)
    with pytest.raises(SystemExit, match=r"do not hold the decoded training image: data\.train_cache\.\d+\.\d+_lr\.npy"):
        train_mod.train(args(d, iters=4, resume="auto"), env.cfg)
    nothing_completed(env, d, "run")


def test_training_image_change_stops_the_run(env, monkeypatch):
    d = env.tmp / "run"
    at_step(monkeypatch, 2, lambda: append_byte(train_image(env)))
    with pytest.raises(SystemExit, match=r"(?s)training inputs changed during the run.*!= manifest") as e:
        train_mod.train(args(d, iters=4), env.cfg)
    print(f"\nSTOPPED: {e.value}")
    assert ckpts(d) == ["iter_0000001.pt"]
    nothing_completed(env, d, "run")


def test_deleted_training_image_stops_the_run(env, monkeypatch):
    d = env.tmp / "run"
    at_step(monkeypatch, 2, lambda: os.remove(train_image(env)))
    with pytest.raises(SystemExit, match="training inputs changed during the run"):
        train_mod.train(args(d, iters=4), env.cfg)
    nothing_completed(env, d, "run")


def test_validation_image_changed_during_validation_is_not_logged(env, monkeypatch):
    env.cfg["train"].update(val_every=2, ckpt_every=1)
    d = env.tmp / "run"
    val_hr = sorted(glob.glob(str(env.root / "DIV2K/DIV2K_valid_HR/*.png")))[0]
    orig_validate, state = train_mod.validate, {}

    def validate(*a, **k):
        if "orig" not in state:
            state["orig"] = append_byte(val_hr)
        return orig_validate(*a, **k)
    monkeypatch.setattr(train_mod, "validate", validate)
    with pytest.raises(SystemExit, match=r"after the validation at stage iteration 2; its result was not logged"):
        train_mod.train(args(d, iters=4), env.cfg)
    val = [json.loads(ln) for ln in open(d / "val_log.jsonl")] if (d / "val_log.jsonl").exists() else []
    assert [v["stage_iter"] for v in val] == []                      # the validation was not logged
    assert ckpts(d)[-1] == "iter_0000002.pt"
    # restored: the resume runs that validation again and completes
    monkeypatch.setattr(train_mod, "validate", orig_validate)
    restore_image(val_hr, state["orig"])
    train_mod.train(args(d, iters=4, resume="auto"), env.cfg)
    val = [json.loads(ln) for ln in open(d / "val_log.jsonl")]
    assert [v["stage_iter"] for v in val] == [2, 4] and val[0].get("redone_after_resume")


def test_change_after_the_last_checkpoint_blocks_final_completion(env, monkeypatch):
    d = env.tmp / "run"
    orig_save, state = train_mod.save_training_state, {}

    def save(run_dir, it, st, *a, **k):
        out = orig_save(run_dir, it, st, *a, **k)
        if it == 2:
            state["f"] = cache_file(env)
            state["orig"] = flip_last_byte(state["f"])
        return out
    monkeypatch.setattr(train_mod, "save_training_state", save)
    with pytest.raises(SystemExit, match=r"before final.pt and its completed-run record are written"):
        train_mod.train(args(d, iters=2), env.cfg)
    nothing_completed(env, d, "run")
    monkeypatch.setattr(train_mod, "save_training_state", orig_save)
    restore(state["f"], state["orig"])
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert (d / "final.json").exists()


def test_change_undone_between_checks_is_not_detected(env, monkeypatch):
    """Documents the residual limit: a change made and undone between two checks goes unnoticed."""
    d = env.tmp / "run"
    state = {}
    at_step(monkeypatch, 1, lambda: state.update(orig=flip_last_byte(cache_file(env))))
    orig = trainer_mod.Trainer.train_step

    def step_then_undo(self, *a, **k):
        out = orig(self, *a, **k)
        if "orig" in state and "undone" not in state:
            restore(cache_file(env), state["orig"])
            state["undone"] = True
        return out
    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step_then_undo)
    train_mod.train(args(d, iters=2), env.cfg)
    assert state.get("undone") and (d / "final.json").exists()


# ============================================================================= read-only data
NOBODY = 65534


def owner_can_open_for_writing(path):
    """Try to open `path` for writing (nothing is written) as an UNPRIVILEGED process that owns the
    file, so only the file's permission bits decide. Under root (this container, Colab) the attempt
    runs in a forked child that drops to uid/gid 65534 after the file is chowned to it."""
    if os.geteuid() != 0:
        try:
            os.close(os.open(path, os.O_WRONLY))
            return True
        except PermissionError:
            return False
    st = os.lstat(path)
    d = os.path.dirname(os.path.abspath(path))
    assert os.stat(d).st_mode & 0o001, f"{d} must be searchable for the unprivileged child"
    os.chown(path, NOBODY, NOBODY)
    dfd = os.open(d, os.O_RDONLY)
    try:
        pid = os.fork()
        if pid == 0:                                           # child: syscalls only, then _exit
            code = 2
            try:
                os.setgroups([])
                os.setgid(NOBODY)
                os.setuid(NOBODY)
                os.close(os.open(os.path.basename(path), os.O_WRONLY, dir_fd=dfd))
                code = 0
            except PermissionError:
                code = 1
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
    finally:
        os.close(dfd)
        os.chown(path, st.st_uid, st.st_gid)
    code = os.waitstatus_to_exitcode(status)
    assert code in (0, 1), f"write attempt on {path} failed for another reason (exit {code})"
    return code == 0


def writable_control(path):
    """Same folder, same owner handling, write bits set: the attempt must succeed (proves the
    mechanism, so a 'denied' result really comes from the permission bits)."""
    c = os.path.join(os.path.dirname(path), "zz_control_writable.tmp")
    with open(c, "wb") as f:
        f.write(b"x")
    os.chmod(c, 0o644)
    try:
        return owner_can_open_for_writing(c)
    finally:
        os.remove(c)


def test_run_inputs_are_read_only_once_hashed(env):
    """Training images, validation images, npy cache files and the manifest of a run refuse writes
    once the run has hashed them (tested by write attempts, not only by the permission bits)."""
    env.cfg["train"]["val_every"] = 1
    train_mod.train(args(env.tmp / "run", iters=1), env.cfg)
    train_png = train_image(env)
    val_png = sorted(glob.glob(str(env.root / "DIV2K/DIV2K_valid_HR/*.png")))[0]
    files = [train_png, val_png, cache_file(env), str(env.root / "manifest.csv")]
    for p in files:
        assert writable_control(p), p
        assert not owner_can_open_for_writing(p), f"{p} is still writable"
    if os.geteuid() == 0:                 # documented limit: root ignores permission bits
        os.close(os.open(files[0], os.O_WRONLY))


def test_protect_data_script(tmp_path):
    from scripts.protect_data import main
    root = tmp_path / "data"
    (root / "DIV2K/DIV2K_train_HR").mkdir(parents=True)
    (root / "DIV2K/DIV2K_valid_HR").mkdir(parents=True)
    (root / "benchmark").mkdir()
    os.chmod(root, 0o755)
    img, val = root / "DIV2K/DIV2K_train_HR/0001.png", root / "DIV2K/DIV2K_valid_HR/0801.png"
    man, bench = root / "manifest.csv", root / "benchmark/x.png"
    for p in (img, val, man, bench):
        p.write_bytes(b"synthetic")
        os.chmod(p, 0o644)
    (root / "DIV2K/link.png").symlink_to(bench)
    before = {p: p.read_bytes() for p in (img, val, man, bench)}
    assert all(owner_can_open_for_writing(str(p)) for p in (img, val, man))      # writable before
    assert main(["--root", str(root)]) == 3                     # 2 images + manifest (link skipped)
    for p in (img, val, man):
        assert not owner_can_open_for_writing(str(p)), p        # a real write attempt is refused
    assert owner_can_open_for_writing(str(bench))               # benchmark/ never touched
    assert os.stat(bench).st_mode & 0o777 == 0o644
    assert os.stat(root / "DIV2K/DIV2K_train_HR").st_mode & stat.S_IWUSR   # folders stay writable
    assert main(["--root", str(root), "--unlock"]) == 3
    assert all(owner_can_open_for_writing(str(p)) for p in (img, val, man))      # writable again
    assert {p: p.read_bytes() for p in (img, val, man, bench)} == before          # contents unchanged
