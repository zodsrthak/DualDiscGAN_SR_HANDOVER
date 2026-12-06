"""Phase 5 rebuild, Stage 3: Stage-1 snapshot creation and verification before Stage 2 uses it.

CPU only, tiny generator, synthetic images (never DIV2K test sets, never BSD100/Urban100).
Uses the Stage-2 fixtures: private copy of the synthetic data, private completed-run records folder.
"""
import copy
import json
import os
import shutil

import pytest
import torch

import pilot.identity as ident_mod
import pilot.records as rec_mod
import pilot.snapshot as snap_mod
import train as train_mod
from tests.conftest import REPO
from tests.test_p5_resume import Disconnect, args, env, interrupted_run, sha  # noqa: F401 (env = fixture)

S1_ITERS = 2          # the env fixture sets train.stage1_iters = 2


# ----------------------------------------------------------------------------- helpers
@pytest.fixture
def s1(env):
    """A finished Stage-1 run (the snapshot is its final.pt)."""
    d = env.tmp / "s1"
    train_mod.train(args(d, iters=S1_ITERS), env.cfg)
    return d


def files_state(*roots):
    out = {}
    for r in roots:
        for p in r.rglob("*"):
            if p.is_file():
                out[str(p)] = (sha(p), p.stat().st_mtime_ns)
    return out


def stage2(env, snapshot, name="s2", arm="dual", cfg=None, **kw):
    train_mod.train(args(env.tmp / name, stage=2, arm=arm, iters=2, snapshot=str(snapshot), **kw), cfg or env.cfg)
    return env.tmp / name


def rejected(env, snapshot, match, name="s2", cfg=None, **kw):
    """Stage 2 must refuse; nothing of the Stage-1 run, the records or the Stage-2 folder may change."""
    before = files_state(env.tmp / "s1", env.records)
    with pytest.raises(SystemExit, match=match) as e:
        stage2(env, snapshot, name=name, cfg=cfg, **kw)
    print(f"\nREJECTED: {e.value}")
    assert files_state(env.tmp / "s1", env.records) == before
    assert not (env.tmp / name).exists()                     # refused before anything was created
    return str(e.value)


def edit_json(path, **changes):
    d = json.load(open(path))
    d.update(changes)
    open(path, "w").write(json.dumps(d))


def resave(path, change):
    ck = torch.load(path, weights_only=False)
    change(ck)
    torch.save(ck, path)


def cfg_with(env, **dotted):
    c = copy.deepcopy(env.cfg)
    for k, v in dotted.items():
        node = c
        *parents, last = k.split("__")
        for p in parents:
            node = node[p]
        node[last] = v
    return c


# ----------------------------------------------------------------------------- snapshot creation
def test_stage1_snapshot_is_complete_and_recorded(env, s1):
    snap = torch.load(s1 / "final.pt", weights_only=False)
    assert set(snap) == {"stage_iter", "global_offset", "run_identity", "evidence", "trainer"}   # evidence: Stage 5
    assert set(snap["trainer"]) == snap_mod.STAGE1_TRAINER_KEYS
    assert (snap["stage_iter"], snap["global_offset"], snap["trainer"]["stage"], snap["trainer"]["arm"]) == \
           (S1_ITERS, 0, 1, "baseline")
    fj = json.load(open(s1 / "final.json"))
    rec = json.load(open(env.records / "s1.json"))
    assert fj["sha256"] == rec["final_pt_sha256"] == sha(s1 / "final.pt")
    assert fj["run_identity_sha256"] == rec["run_identity_sha256"] == ident_mod.identity_sha256(snap["run_identity"])
    assert rec["stage"] == 1 and rec["total_iters"] == S1_ITERS and rec["status"] == "complete"
    assert snap["evidence"] == rec["evidence"] and fj["evidence_sha256"] == rec["evidence_sha256"]


def test_final_checkpoint_is_read_back_before_it_is_recorded(env, monkeypatch):
    """If final.pt does not read back to the saved values (e.g. storage corrupts it), there is no
    completed-run record and no final.json, so it can never become a snapshot."""
    real = train_mod.atomic_save

    def corrupting_save(obj, path):
        out = real(obj, path)
        if os.path.basename(path) == "final.pt":
            resave(path, lambda ck: ck["trainer"]["G"].update(
                {k: v + 1 for k, v in ck["trainer"]["G"].items()}))
        return out

    monkeypatch.setattr(train_mod, "atomic_save", corrupting_save)
    d = env.tmp / "s1"
    with pytest.raises(RuntimeError, match="does not read back to the saved values"):
        train_mod.train(args(d, iters=S1_ITERS), env.cfg)
    assert (d / "final.pt").exists() and not (d / "final.json").exists()
    assert not (env.records / "s1.json").exists()


# ----------------------------------------------------------------------------- accepted snapshots
@pytest.mark.parametrize("arm", ["baseline", "spectral_loss", "dual"])
def test_verified_snapshot_starts_every_stage2_arm(env, s1, arm):
    before = files_state(s1)
    rec_before = sha(env.records / "s1.json")
    d = stage2(env, s1 / "final.pt", arm=arm)
    info = [json.loads(ln) for ln in open(d / "run_info.jsonl")][-1]
    extra = info                                       # run_info.jsonl: one flat entry per (re)start
    assert extra["snapshot_sha256"] == sha(s1 / "final.pt") and extra["stage1_run_id"] == "s1"
    assert extra["stage1_iters"] == S1_ITERS
    s2 = torch.load(d / "final.pt", weights_only=False)
    assert s2["global_offset"] == S1_ITERS and s2["run_identity"]["snapshot_sha256"] == sha(s1 / "final.pt")
    assert files_state(s1) == before and sha(env.records / "s1.json") == rec_before   # snapshot untouched


def test_stage2_starts_from_the_snapshot_weights(env, s1, monkeypatch):
    import trainer as trainer_mod
    seen = {}
    orig = trainer_mod.Trainer.load_state_dict

    def spy(self, s, strict_arm=True):
        out = orig(self, s, strict_arm)
        seen["G"] = {k: v.detach().clone() for k, v in self.G.state_dict().items()}
        seen["strict"] = strict_arm
        return out

    monkeypatch.setattr(trainer_mod.Trainer, "load_state_dict", spy)
    stage2(env, s1 / "final.pt")
    snapG = torch.load(s1 / "final.pt", weights_only=False)["trainer"]["G"]
    assert seen["strict"] is False
    assert all(torch.equal(seen["G"][k], snapG[k]) for k in snapG)


def test_arm_lambda_and_recovery_lr_df_may_differ_from_stage1(env, s1):
    c = cfg_with(env, loss__lambda_f=0.0005, loss__lambda_fft=100.0, optim__lr_df=2.5e-5)
    stage2(env, s1 / "final.pt", cfg=c)
    assert snap_mod.STAGE2_MAY_DIFFER == ("loss.lambda_f", "loss.lambda_fft", "optim.lr_df")


# ----------------------------------------------------------------------------- unfinished snapshots
def test_copied_stage1_run_is_rejected(env, s1):
    """An exact copy of the finished Stage-1 folder (same bytes, same final.json) is still refused:
    the completed-run record names the folder the run was completed in."""
    shutil.copytree(s1, env.tmp / "s1_copy")
    rejected(env, env.tmp / "s1_copy" / "final.pt",
             rf"(?s){PRE}.*record run folder .*s1'? is not the folder the snapshot is read from .*s1_copy")


def test_snapshot_reached_through_a_symlink_is_accepted(env, s1):
    """The record's folder is compared after resolving symlinks, so a link to the recorded folder
    is the same run; the resolved folder is what Stage 2 records."""
    os.symlink(s1, env.tmp / "s1_link")
    d = stage2(env, env.tmp / "s1_link" / "final.pt")
    info = [json.loads(ln) for ln in open(d / "run_info.jsonl")][-1]
    assert info["stage1_run_dir"] == os.path.realpath(s1)


def test_intermediate_checkpoint_is_rejected(env, s1):
    rejected(env, s1 / "checkpoints/iter_0000002.pt", r"must be the final\.pt of a finished Stage-1 run")


def test_interrupted_stage1_run_is_rejected(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "s1")            # no final.pt at all
    rejected(env, d / "final.pt", r"not finished \(final\.pt missing")


def test_stage1_run_that_died_before_final_json_is_rejected(env, monkeypatch):
    real = train_mod.write_json_atomic
    monkeypatch.setattr(train_mod, "write_json_atomic", lambda p, o: (_ for _ in ()).throw(Disconnect("x"))
                        if os.path.basename(p) == "final.json" else real(p, o))
    d = env.tmp / "s1"
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=S1_ITERS), env.cfg)
    monkeypatch.setattr(train_mod, "write_json_atomic", real)
    assert (d / "final.pt").exists() and (env.records / "s1.json").exists()
    rejected(env, d / "final.pt", r"not finished \(final\.json missing")


# ----------------------------------------------------------------------------- tampered snapshots
PRE = "rejected before its contents were loaded"   # phase 1: nothing was unpickled

# One party changed some files (the others still hold the genuine values): caught on the raw bytes,
# final.json and the record, before anything is unpickled.
TAMPER = {
    "snapshot bytes changed": (
        lambda e, d: open(d / "final.pt", "ab").write(b"\0"),
        rf"(?s){PRE}.*SHA-256 .* != final\.json.*record final_pt_sha256"),
    "snapshot and final.json changed together": (
        lambda e, d: (resave(d / "final.pt", lambda ck: ck["trainer"]["G"].update(
            {k: v * 2 for k, v in ck["trainer"]["G"].items()})),
            edit_json(d / "final.json", sha256=sha(d / "final.pt"))),
        rf"(?s){PRE}.*record final_pt_sha256"),
    "stored identity changed, final.json updated": (
        lambda e, d: (resave(d / "final.pt", lambda ck: ck["run_identity"]["data"].update(train_files_sha256="0")),
                      edit_json(d / "final.json", sha256=sha(d / "final.pt"), run_identity_sha256=ident_mod.identity_sha256(
                          torch.load(d / "final.pt", weights_only=False)["run_identity"]))),
        rf"(?s){PRE}.*record final_pt_sha256"),
    "trainer config changed (identity kept), final.json updated": (
        lambda e, d: (resave(d / "final.pt", lambda ck: ck["trainer"]["config"]["loss"].update(lambda_s=0.5)),
                      edit_json(d / "final.json", sha256=sha(d / "final.pt"))),
        rf"(?s){PRE}.*record final_pt_sha256"),
    "file truncated": (lambda e, d: open(d / "final.pt", "r+b").truncate(100),
                       rf"(?s){PRE}.*SHA-256 .* != final\.json"),
    "record missing": (lambda e, d: os.remove(e.records / "s1.json"),
                       rf"(?s){PRE}.*no completed-run record for run id 's1'"),
    "record iterations changed": (lambda e, d: edit_json(e.records / "s1.json", total_iters=3),
                                  rf"(?s){PRE}.*record total_iters: 3 != expected 2"),
    "record status changed": (lambda e, d: edit_json(e.records / "s1.json", status="interrupted"),
                              rf"(?s){PRE}.*record status: 'interrupted'"),
    "record run id changed": (lambda e, d: edit_json(e.records / "s1.json", run_id="other"),
                              rf"(?s){PRE}.*record run_id: 'other' != expected 's1'"),
    "record arm changed": (lambda e, d: edit_json(e.records / "s1.json", arm="dual"),
                           rf"(?s){PRE}.*record arm: 'dual'"),
    "record run folder points elsewhere": (lambda e, d: edit_json(e.records / "s1.json", run_dir=str(e.tmp / "other")),
                                           rf"(?s){PRE}.*record run folder .*other.* is not the folder"),
    "record run folder relative": (lambda e, d: edit_json(e.records / "s1.json", run_dir="s1"),
                                   rf"(?s){PRE}.*record run folder 's1' is not the folder"),
    "record run folder missing": (lambda e, d: edit_json(e.records / "s1.json", run_dir=None),
                                  rf"(?s){PRE}.*record run folder None is not the folder"),
    "record identity changed": (lambda e, d: edit_json(e.records / "s1.json", run_identity_sha256="0" * 64),
                                r"identity stored in the snapshot .* != record"),
    "record malformed": (lambda e, d: (e.records / "s1.json").write_text('{"run_id": "s1", "final_pt'),
                         r"record .*s1\.json is unreadable"),
    "record not a JSON object": (lambda e, d: (e.records / "s1.json").write_text("[1, 2]"),
                                 r"record .*s1\.json is not a JSON object"),
    "final.json iterations changed": (lambda e, d: edit_json(d / "final.json", stage_iters=3),
                                      rf"(?s){PRE}.*final\.json says stage 1 with 3 iterations"),
    "final.json iterations as float": (lambda e, d: edit_json(d / "final.json", stage_iters=2.0),
                                       rf"(?s){PRE}.*final\.json says stage 1 with 2\.0 iterations"),
    "final.json run id points elsewhere": (lambda e, d: edit_json(d / "final.json", run_id="other"),
                                           rf"(?s){PRE}.*no completed-run record for run id 'other'"),
    "final.json run id escapes the records folder": (
        lambda e, d: edit_json(d / "final.json", run_id="../s1/final"), rf"(?s){PRE}.*not a valid run id"),
    "final.json run id missing": (lambda e, d: edit_json(d / "final.json", run_id=None),
                                  rf"(?s){PRE}.*final\.json run id None is not a valid run id"),
    "final.json malformed": (lambda e, d: (d / "final.json").write_text('{"sha256": "ab'),
                             r"final\.json .* is unreadable"),
    "final.json not a JSON object": (lambda e, d: (d / "final.json").write_text('"final"'),
                                     r"final\.json .* is not a JSON object"),
}


@pytest.mark.parametrize("what", sorted(TAMPER))
def test_tampered_snapshot_is_rejected(env, s1, what):
    tamper, match = TAMPER[what]
    tamper(env, s1)
    rejected(env, s1 / "final.pt", match)


def forge(env, d, change=None, raw=None):
    """Consistent forgery by someone who can edit final.pt, final.json AND the record: every hash
    is updated to match, so only the content checks (phase 2) can catch it."""
    fj_upd, rec_upd = {}, {}
    if change:                         # only the genuine file (written by the test) is ever loaded here
        ck = torch.load(d / "final.pt", weights_only=False)
        change(ck)
        torch.save(ck, d / "final.pt")
        if isinstance(ck.get("run_identity"), dict):
            new_ident = ident_mod.identity_sha256(ck["run_identity"])
            fj_upd["run_identity_sha256"] = rec_upd["run_identity_sha256"] = new_ident
    if raw:
        raw(d / "final.pt")
    new = sha(d / "final.pt")
    edit_json(d / "final.json", sha256=new, **fj_upd)
    edit_json(env.records / "s1.json", final_pt_sha256=new, **rec_upd)


class Payload:
    """Unpickling this calls open(marker, 'w'): proof of code execution if it ever happens."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _payload(env):
    marker = str(env.tmp / "PAYLOAD_EXECUTED")
    return marker, lambda p: torch.save({"trainer": {"stage": 1}, "x": Payload(marker)}, p)


FORGED = {
    "stored identity changed": (lambda ck: ck["run_identity"]["data"].update(train_files_sha256="0"),
                                r"Stage-2 run identity differs .*data\.train_files_sha256"),
    "trainer config changed (identity kept)": (
        lambda ck: ck["trainer"]["config"]["loss"].update(lambda_s=0.5),
        r"(?s)config in the trainer state does not match.*config differs .*loss\.lambda_s"),
    "iterations changed": (lambda ck: ck.update(stage_iter=3), r"holds 3 Stage-1 iterations, expected 2"),
    "global offset changed": (lambda ck: ck.update(global_offset=5), r"global offset 5 != 0"),
    "trainer stage changed": (lambda ck: ck["trainer"].update(stage=2), r"stage 2 arm 'baseline', not Stage 1"),
    "D_f added": (lambda ck: ck["trainer"].update(D_f={}), r"trainer state keys \['D_f'\] differ"),
    "config removed": (lambda ck: ck["trainer"].pop("config"), r"no config in the trainer state"),
    "identity removed": (lambda ck: ck.pop("run_identity"), r"no run identity stored in the snapshot"),
    "init hash changed": (lambda ck: ck["run_identity"]["model"].update(init_checkpoint_sha256="0" * 64),
                          r"did not start from the pinned init"),
}


@pytest.mark.parametrize("what", sorted(FORGED))
def test_consistently_forged_snapshot_is_rejected_by_its_content(env, s1, what):
    change, match = FORGED[what]
    forge(env, s1, change=change)
    msg = rejected(env, s1 / "final.pt", match)
    assert PRE not in msg                                     # the hashes all agreed; content caught it


def test_unloadable_bytes_with_matching_hashes_are_rejected(env, s1):
    forge(env, s1, raw=lambda p: open(p, "r+b").truncate(100))
    rejected(env, s1 / "final.pt", r"cannot be loaded as a plain checkpoint")


def test_code_in_a_snapshot_is_never_executed(env, s1):
    """A pickle payload is never run: if its hashes do not match the record it is not unpickled at
    all; if they do (consistent forgery) the restricted loader refuses it."""
    marker, write = _payload(env)
    write(s1 / "final.pt")                                     # hashes NOT updated
    rejected(env, s1 / "final.pt", rf"(?s){PRE}.*record final_pt_sha256")
    assert not os.path.exists(marker)
    forge(env, s1, raw=write)                                  # hashes updated everywhere
    rejected(env, s1 / "final.pt", r"cannot be loaded as a plain checkpoint")
    assert not os.path.exists(marker)
    torch.load(s1 / "final.pt", weights_only=False)            # the payload is real: an unrestricted
    assert os.path.exists(marker)                              # load WOULD have executed it


def test_forged_stage2_checkpoint_is_not_a_stage1_snapshot(env, s1):
    d2 = stage2(env, s1 / "final.pt", name="other_s2")
    shutil.copy(d2 / "final.pt", s1 / "final.pt")
    forge(env, s1)                                             # hashes made to match the Stage-2 bytes
    rejected(env, s1 / "final.pt", r"(?s)stage 2 arm 'dual', not Stage 1.*D_f.*global offset 2 != 0")


def test_record_is_checked_again_when_stage2_resumes(env, s1, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "s2", stage=2, arm="dual", snapshot=str(s1 / "final.pt"))
    os.remove(env.records / "s1.json")                    # record lost after Stage 2 started
    with pytest.raises(SystemExit, match="no completed-run record for run id 's1'"):
        train_mod.train(args(d, stage=2, arm="dual", resume="auto", snapshot=str(s1 / "final.pt")), env.cfg)
    assert not (d / "final.pt").exists()


def test_file_changed_while_being_checked(env, s1):
    """The Stage-2 identity hashes the snapshot file before the check reads it; if the two reads
    differ, the snapshot is rejected (check and use rely on one read)."""
    ident = {"snapshot_sha256": "f" * 64}
    with pytest.raises(snap_mod.SnapshotError, match="changed after the Stage-2 run identity was computed"):
        snap_mod.load_verified_snapshot(str(s1 / "final.pt"), env.cfg, ident, str(env.records), S1_ITERS)


# ----------------------------------------------------------------------------- mismatched snapshots
def test_wrong_number_of_stage1_iterations_is_rejected(env):
    d = env.tmp / "s1"
    train_mod.train(args(d, iters=3), env.cfg)            # a genuine, consistent 3-iteration run
    msg = rejected(env, d / "final.pt", rf"(?s){PRE}.*final\.json says stage 1 with 3 iterations")
    assert "record total_iters: 3 != expected 2" in msg
    stage2(env, d / "final.pt", stage1_iters=3)           # accepted when 3 is what is expected


def test_stage2_checkpoint_is_not_a_stage1_snapshot(env, s1):
    d2 = stage2(env, s1 / "final.pt", name="other_s2")
    rejected(env, d2 / "final.pt", rf"(?s){PRE}.*final\.json says stage 2.*record stage: 2 != expected 1")


@pytest.mark.parametrize("key,value,match", [
    ("loss__lambda_s", 0.01, r"config differs .*loss\.lambda_s"),
    ("seed", 1, r"config differs .*seed"),
    ("data__augment", False, r"config differs .*data\.augment"),
    ("optim__lr_g", 2e-4, r"config differs .*optim\.lr_g"),
    ("disc_spectral__lrelu_slope", 0.1, r"config differs .*disc_spectral\.lrelu_slope"),
    ("train__lr_gamma", 0.1, r"config differs .*train\.lr_gamma"),
    ("optim__amp", 0, r"config differs .*optim\.amp"),          # False vs 0: equal in Python, not here
    ("rse__num_bins", 64.0, r"config differs .*rse\.num_bins"),   # 64 vs 64.0
])
def test_incompatible_stage2_config_is_rejected(env, s1, key, value, match):
    rejected(env, s1 / "final.pt", match, cfg=cfg_with(env, **{key: value}))


def test_different_training_images_are_rejected(env, s1):
    rejected(env, s1 / "final.pt", r"identity differs .*data\.train_files", limit=3)


def test_unpinned_init_is_rejected(env, s1):
    c = cfg_with(env, generator__init_sha256="0" * 64)
    rejected(env, s1 / "final.pt", r"(?s)did not start from the pinned init.*generator\.init_sha256", cfg=c)


def test_changed_code_between_stages_is_rejected(env, monkeypatch):
    code = env.tmp / "code"
    for f in ident_mod.code_files():
        os.makedirs(code / os.path.dirname(f), exist_ok=True)
        shutil.copy(os.path.join(REPO, f), code / f)
    monkeypatch.setattr(ident_mod, "REPO", str(code))
    train_mod.train(args(env.tmp / "s1", iters=S1_ITERS), env.cfg)
    with open(code / "losses.py", "a") as f:
        f.write("\n# changed between Stage 1 and Stage 2\n")
    rejected(env, env.tmp / "s1/final.pt", r"identity differs .*code\.losses\.py")


def test_changed_software_between_stages_is_rejected(env, s1, monkeypatch):
    import numpy
    monkeypatch.setattr(numpy, "__version__", "0.0-other")
    rejected(env, s1 / "final.pt", r"identity differs .*software\.numpy")


def test_different_gpu_model_is_not_a_mismatch(env, s1, monkeypatch):
    monkeypatch.setattr(ident_mod, "_gpu_name", lambda: "Some Other GPU")
    stage2(env, s1 / "final.pt")


def test_all_problems_of_a_phase_are_reported_together(env, s1):
    edit_json(env.records / "s1.json", total_iters=9, status="x")
    edit_json(s1 / "final.json", stage_iters=7)
    msg = rejected(env, s1 / "final.pt", PRE, cfg=cfg_with(env, loss__lambda_s=0.01))
    for part in ("record total_iters: 9", "record status: 'x'", "final.json says stage 1 with 7"):
        assert part in msg
    assert "loss.lambda_s" not in msg                          # content is only examined after phase 1


def test_all_content_problems_are_reported_together(env, s1):
    forge(env, s1, change=lambda ck: ck.update(global_offset=5))
    msg = rejected(env, s1 / "final.pt", "rejected; nothing was changed", cfg=cfg_with(env, loss__lambda_s=0.01))
    for part in ("global offset 5 != 0", "loss.lambda_s"):
        assert part in msg
