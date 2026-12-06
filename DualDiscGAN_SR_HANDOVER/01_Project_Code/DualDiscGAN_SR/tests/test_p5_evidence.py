"""Phase 5, Stage 5 group 2: run evidence (pilot/evidence.py) - capture and integrity verification.

Synthetic CPU fixtures only (tiny model, synthetic images; no BSD100 / Urban100, no GPU).
Unit tests build log files by hand; integration tests run train.py's train() for a few iterations.
"""
import json
import math
import os
import shutil

import pytest
import torch

import pilot.records as rec_mod
import train as train_mod
import trainer as trainer_mod
from pilot import evidence as ev_mod
from pilot.evidence import EvidenceError
from tests.test_p5_resume import args, crash_at, Disconnect, env, fake_val, interrupted_run  # noqa: F401 (fixtures)


# ----------------------------------------------------------------------------- unit: synthetic logs
def meta(**kw):
    m = {"run_id": "r", "mode": "pilot", "stage": 2, "arm": "dual", "recovery": False, "total_iters": 8,
         "limit_images": 200, "lambda_f": 0.005, "lambda_fft": 0.1, "spectral_ramp_iters": 4,
         "lr": {"g": 1e-4, "ds": 1e-4, "df": 5e-5}, "lr_milestones_frac": [0.5, 0.75], "lr_gamma": 0.5,
         "log_every": 2, "val_every": 4, "expected_val_images": 3, "p7_window_iters": 4,
         "run_identity_sha256": "a" * 64, "config_sha256": "b" * 64, "snapshot_sha256": "c" * 64}
    m.update(kw)
    return m


def train_entries(m, step_values=None, windows=None):
    """Log entries for windows [(first, last)] (1-based, inclusive); sums from per-iteration values."""
    total = m["total_iters"]
    windows = windows or [(i + 1, min(i + m["log_every"], total)) for i in range(0, total, m["log_every"])]
    vals = step_values or {it: {"d_f/loss": 0.01 * it, "d_f/real_logit": 3.0 + it, "d_f/fake_logit": -2.0 - it}
                           for it in range(1, total + 1)}
    out = []
    for a, b in windows:
        n = b - a + 1
        sums = {k: 0.0 for k in ev_mod.P7_KEYS}
        for it in range(a, b + 1):
            for k in ev_mod.P7_KEYS:
                sums[k] += vals[it][k]
        e = {k: sums[k] / n for k in ev_mod.P7_KEYS}
        e.update(stage_iter=b, n_iters=n, sums=sums if m["arm"] == "dual" else {},
                 lr_factor=ev_mod.lr_factor_at(b - 1, total, m["lr_milestones_frac"], m["lr_gamma"]))
        out.append(e)
    return out


def val_entries(m, at=None):
    at = ev_mod.expected_validations(m["total_iters"], m["val_every"]) if at is None else at
    return [{"stage_iter": s, "lpips": 0.2 + s / 100, "rse_hf": 1.0 + s / 10, "psnr_y": 25.0,
             "num_images": m["expected_val_images"], "expected_images": m["expected_val_images"],
             "complete": True} for s in at]


def write_logs(d, train, val, raw_tail=b""):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "train_log.jsonl"), "wb") as f:
        f.write(b"".join(json.dumps(e).encode() + b"\n" for e in train) + raw_tail)
    with open(os.path.join(d, "val_log.jsonl"), "wb") as f:
        f.write(b"".join(json.dumps(e).encode() + b"\n" for e in val))


def test_valid_logs_give_evidence_with_exact_p7_window(tmp_path):
    m = meta()
    write_logs(tmp_path, train_entries(m), val_entries(m))
    ev = ev_mod.build_evidence(str(tmp_path), m)
    assert list(ev["validations"]) == ["4", "8"]
    p7 = ev["p7"]
    # last 4 iterations: 5..8, exact means of the per-iteration values
    its = range(5, 9)
    assert p7["complete"] and p7["n_iters"] == 4 and (p7["first_iter"], p7["last_iter"]) == (5, 8)
    assert p7["d_f_loss_mean"] == math.fsum([0.01 * i + 0.01 * (i + 1) for i in (5, 7)]) / 4
    assert p7["real_logit_mean"] == math.fsum([(3.0 + i) + (3.0 + i + 1) for i in (5, 7)]) / 4
    assert p7["logit_gap_mean"] == p7["real_logit_mean"] - p7["fake_logit_mean"]
    assert abs(p7["d_f_loss_mean"] - sum(0.01 * i for i in its) / 4) < 1e-12
    assert ev["logs"]["train_log"]["entries"] == 4 and ev["logs"]["val_log"]["entries"] == 2
    assert ev_mod.evidence_sha256(ev) == ev_mod.evidence_sha256(json.loads(json.dumps(ev)))


def test_p7_is_none_for_other_arms_and_incomplete_when_the_window_is_not_covered(tmp_path):
    m = meta(arm="spectral_loss")
    write_logs(tmp_path, train_entries(m), val_entries(m))
    assert ev_mod.build_evidence(str(tmp_path), m)["p7"] is None
    m = meta(p7_window_iters=3)                       # windows end at 2, 4, 6, 8: none starts at 6
    write_logs(tmp_path, train_entries(m), val_entries(m))
    p7 = ev_mod.build_evidence(str(tmp_path), m)["p7"]
    assert p7["complete"] is False and "starts at iteration 6" in p7["reason"]
    m = meta(p7_window_iters=1000)                    # longer than the run: covers what exists, not complete
    write_logs(tmp_path, train_entries(m), val_entries(m))
    p7 = ev_mod.build_evidence(str(tmp_path), m)["p7"]
    assert p7["complete"] is False and p7["n_iters"] == 8


def _broken(m, case):
    tr, va, tail = train_entries(m), val_entries(m), b""
    if case == "gap":
        del tr[1]
    elif case == "overlap":
        tr[1]["n_iters"] = 3
    elif case == "duplicate":
        tr.insert(2, dict(tr[1]))
    elif case == "missing_end":
        tr = tr[:-1]
    elif case == "extra_window":
        tr.append(dict(tr[-1], stage_iter=10))
    elif case == "no_n_iters":
        del tr[0]["n_iters"]
    elif case == "wrong_lr_factor":
        tr[3]["lr_factor"] = 1.0                      # 7..8 must be 0.25
    elif case == "half_line":
        tail = b'{"stage_iter": 9, "n_'
    elif case == "bad_json_line":
        tail = b"{broken}\n"
    elif case == "missing_validation":
        va = va[1:]
    elif case == "extra_validation":
        va.append(dict(va[-1], stage_iter=6))
    elif case == "duplicate_validation":
        va.insert(1, dict(va[0]))
    elif case == "incomplete_validation":
        va[1]["complete"] = False
    elif case == "fewer_images":
        va[0]["num_images"] = 2
    elif case == "nan_metric":
        va[1]["rse_hf"] = float("nan")
    elif case == "missing_p7_sums":
        del tr[-1]["sums"]["d_f/loss"]
    return tr, va, tail


BROKEN = {"gap": "expected to start", "overlap": "expected to start", "duplicate": "expected to start",
          "missing_end": "not 1..8", "extra_window": "covers iterations 1..10, not 1..8", "no_n_iters": "no valid n_iters",
          "wrong_lr_factor": "lr_factor", "half_line": "last line is incomplete", "bad_json_line": "not valid JSON",
          "missing_validation": "expected exactly", "extra_validation": "expected exactly",
          "duplicate_validation": "expected exactly", "incomplete_validation": "not complete",
          "fewer_images": "not complete", "nan_metric": "not finite", "missing_p7_sums": "window sums"}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_defective_logs_are_refused(tmp_path, case):
    m = meta()
    write_logs(tmp_path, *_broken(m, case))
    with pytest.raises(EvidenceError, match=BROKEN[case]):
        ev_mod.build_evidence(str(tmp_path), m)


def test_checkpoint_log_state_detects_any_change_to_the_checkpointed_part(tmp_path):
    m = meta()
    write_logs(tmp_path, train_entries(m)[:2], val_entries(m, [4]))
    stored = ev_mod.log_state(str(tmp_path))
    assert ev_mod.check_logs_against_checkpoint(str(tmp_path), stored) == []
    p = tmp_path / "train_log.jsonl"
    data = p.read_bytes()
    p.write_bytes(data[:10] + bytes([data[10] ^ 1]) + data[11:])           # one bit
    assert "was modified" in ev_mod.check_logs_against_checkpoint(str(tmp_path), stored)[0]
    p.write_bytes(data[:-5])                                                 # truncated
    assert "is shorter" in ev_mod.check_logs_against_checkpoint(str(tmp_path), stored)[0]
    p.write_bytes(data)
    (tmp_path / "val_log.jsonl").unlink()                                    # deleted
    assert "is shorter" in ev_mod.check_logs_against_checkpoint(str(tmp_path), stored)[0]
    assert "no log state" in ev_mod.check_logs_against_checkpoint(str(tmp_path), None)[0]


def test_lines_after_the_checkpoint_are_moved_aside_never_deleted(tmp_path):
    m = meta()
    tr, va = train_entries(m), val_entries(m)
    write_logs(tmp_path, tr[:2], va[:0])                 # checkpoint at 4, before its validation
    stored = ev_mod.log_state(str(tmp_path))
    later_train = json.dumps(tr[2]).encode() + b"\n" + b'{"stage_iter": 8, "n'
    later_val = json.dumps(va[0]).encode() + b"\n" + json.dumps(va[1]).encode() + b"\n"
    with open(tmp_path / "train_log.jsonl", "ab") as f:
        f.write(later_train)
    with open(tmp_path / "val_log.jsonl", "ab") as f:
        f.write(later_val)
    head_train = (tmp_path / "train_log.jsonl").read_bytes()[:stored["train_log"]["bytes"]]
    sides = ev_mod.restore_logs_to_checkpoint(str(tmp_path), stored, 4)
    # nothing written after the checkpoint stays official, not even the complete validation of iteration 4
    assert (tmp_path / "train_log.jsonl").read_bytes() == head_train
    assert (tmp_path / "val_log.jsonl").read_bytes() == b""
    assert sorted(os.path.basename(s) for s in sides) == ["train_log.after_iter_4.0.jsonl",
                                                          "val_log.after_iter_4.0.jsonl"]
    assert (tmp_path / "train_log.after_iter_4.0.jsonl").read_bytes() == later_train
    assert (tmp_path / "val_log.after_iter_4.0.jsonl").read_bytes() == later_val
    # a second cut at the same iteration never overwrites the first side file
    with open(tmp_path / "train_log.jsonl", "ab") as f:
        f.write(b"x\n")
    ev_mod.restore_logs_to_checkpoint(str(tmp_path), stored, 4)
    assert (tmp_path / "train_log.after_iter_4.0.jsonl").read_bytes() == later_train
    assert (tmp_path / "train_log.after_iter_4.1.jsonl").read_bytes() == b"x\n"


@pytest.mark.parametrize("later", ["complete", "incomplete", "edited", "truncated", "malformed"])
def test_every_validation_written_after_the_checkpoint_is_archived_byte_for_byte(tmp_path, later):
    m = meta()
    va = val_entries(m)
    write_logs(tmp_path, train_entries(m)[:2], [])
    stored = ev_mod.log_state(str(tmp_path))
    line = json.dumps(va[0]).encode() + b"\n"
    raw = {"complete": line, "incomplete": json.dumps(dict(va[0], complete=False)).encode() + b"\n",
           "edited": json.dumps(dict(va[0], lpips=0.0)).encode() + b"\n", "truncated": line[:-9],
           "malformed": b"{not json}\n"}[later]
    with open(tmp_path / "val_log.jsonl", "ab") as f:
        f.write(raw)
    sides = ev_mod.restore_logs_to_checkpoint(str(tmp_path), stored, 4)
    assert (tmp_path / "val_log.jsonl").read_bytes() == b""
    assert [os.path.basename(x) for x in sides] == ["val_log.after_iter_4.0.jsonl"]
    assert (tmp_path / "val_log.after_iter_4.0.jsonl").read_bytes() == raw


def test_side_files_are_never_read_as_results(tmp_path):
    m = meta()
    write_logs(tmp_path, train_entries(m), val_entries(m))
    ev = ev_mod.build_evidence(str(tmp_path), m)
    (tmp_path / "val_log.after_iter_4.0.jsonl").write_bytes(
        json.dumps(dict(val_entries(m)[0], lpips=0.0)).encode() + b"\n")
    (tmp_path / "train_log.after_iter_4.0.jsonl").write_bytes(b"{}\n")
    assert ev_mod.build_evidence(str(tmp_path), m) == ev


def test_failed_marker_is_exclusive(tmp_path):
    ev_mod.mark_failed(str(tmp_path), "r", "first reason")
    ev_mod.mark_failed(str(tmp_path), "r", "second reason")
    assert ev_mod.failed_marker(str(tmp_path))["reason"] == "first reason"


def test_evidence_hash_refuses_non_json_values():
    with pytest.raises(EvidenceError):
        ev_mod.evidence_sha256({"x": float("nan")})


# ----------------------------------------------------------------------------- integration: train.py
def finished(env, name="done", **kw):
    d = env.tmp / name
    train_mod.train(args(d, iters=kw.pop("iters", 4), **kw), env.cfg)
    return d


def record(env, name="done"):
    return json.load(open(env.records / f"{name}.json"))


def test_a_finished_run_carries_its_evidence_everywhere_and_verifies(env):
    env.cfg["train"].update(val_every=2, log_every=1)
    d = finished(env)
    rec, fj = record(env), json.load(open(d / "final.json"))
    st = torch.load(d / "final.pt", weights_only=True)
    ev = rec["evidence"]
    assert st["evidence"] == ev and rec["evidence_sha256"] == fj["evidence_sha256"] == ev_mod.evidence_sha256(ev)
    assert rec["final_pt_bytes"] == os.path.getsize(d / "final.pt")
    assert "evidence_sha256" in rec_mod.KEY_FIELDS
    assert ev["run_id"] == "done" and ev["mode"] == "test" and ev["total_iters"] == 4
    assert list(ev["validations"]) == ["2", "4"] and ev["p7"] is None and ev["lr"]["g"] == env.cfg["optim"]["lr_g"]
    assert ev["logs"]["train_log"]["entries"] == 4
    assert ev_mod.verify_completed_run(rec) == ([], {"evidence": ev, "identity": st["run_identity"],
                                                     "config": st["trainer"]["config"]})
    log = [json.loads(ln) for ln in open(d / "train_log.jsonl")]
    assert [e["n_iters"] for e in log] == [1, 1, 1, 1]


def _flip(path):
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 1
    open(path, "wb").write(bytes(data))


TAMPER = {
    "train_log_bit": (lambda d, r: _flip(d / "train_log.jsonl"), "evidence rebuilt|logs:"),
    "val_log_appended": (lambda d, r: open(d / "val_log.jsonl", "a").write(open(d / "val_log.jsonl").readline()),
                         "logs:"),
    "train_log_truncated": (lambda d, r: (d / "train_log.jsonl").write_text(
        "".join(open(d / "train_log.jsonl").readlines()[:-1])), "logs:"),
    "final_pt_missing": (lambda d, r: (d / "final.pt").unlink(), "is not available"),
    "final_pt_replaced": (lambda d, r: shutil.copy(d.parent / "other" / "final.pt", d / "final.pt"), r"final.pt \("),
    "final_json_hash": (lambda d, r: (d / "final.json").write_text(json.dumps(
        dict(json.load(open(d / "final.json")), evidence_sha256="0" * 64))), "final.json evidence_sha256"),
    "record_evidence_edited": (lambda d, r: r["evidence"]["validations"]["4"].update(lpips=0.0),
                               "does not hash"),
    "record_evidence_rehashed": (lambda d, r: (r["evidence"]["validations"]["4"].update(lpips=0.0),
                                               r.update(evidence_sha256=ev_mod.evidence_sha256(r["evidence"]))),
                                 "evidence in final.pt != record|final.json evidence_sha256"),
    "marked_failed": (lambda d, r: ev_mod.mark_failed(str(d), "done", "test"), "marked failed"),
}


@pytest.mark.parametrize("case", sorted(TAMPER))
def test_any_change_to_a_finished_run_is_detected(env, case):
    env.cfg["train"].update(val_every=2, log_every=1)
    d = finished(env)
    finished(env, "other", iters=2)
    rec = record(env)
    change, match = TAMPER[case]
    change(d, rec)
    problems, _ = ev_mod.verify_completed_run(rec)
    assert problems and any(__import__("re").search(match, p) for p in problems), problems


def test_resuming_a_finished_run_with_an_edited_log_is_refused(env):
    env.cfg["train"].update(val_every=2, log_every=1)
    d = finished(env)
    _flip(d / "val_log.jsonl")
    with pytest.raises(SystemExit, match="evidence:"):
        train_mod.train(args(d, iters=4, resume="auto"), env.cfg)


def test_resume_refuses_an_edited_checkpointed_log_and_marks_the_run_failed(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "r")
    _flip(d / "train_log.jsonl")
    before = sorted(os.listdir(d))
    with pytest.raises(SystemExit, match="was modified.*marked failed"):
        train_mod.train(args(d, resume="auto"), env.cfg)
    assert sorted(os.listdir(d)) == sorted(before + ["failed.json"])
    assert ev_mod.failed_marker(str(d))["status"] == "failed"
    # even with the log restored, a failed run is never resumed (restart under a new run ID)
    with pytest.raises(SystemExit, match="marked failed"):
        train_mod.train(args(d, resume="auto"), env.cfg)
    assert not (d / "final.pt").exists() and not (env.records / "r.json").exists()


def test_lines_written_after_the_checkpoint_are_kept_aside_and_the_run_verifies(env, monkeypatch):
    d = interrupted_run(env, monkeypatch, env.tmp / "r")
    stray = b'{"stage_iter": 3, "n_iters": 1, "g/total": 1.0}\n{"stage_iter": 4, "n_'
    with open(d / "train_log.jsonl", "ab") as f:
        f.write(stray)
    train_mod.train(args(d, resume="auto"), env.cfg)
    assert (d / "train_log.after_iter_2.0.jsonl").read_bytes() == stray
    assert ev_mod.verify_completed_run(record(env, "r"))[0] == []
    assert [json.loads(ln)["stage_iter"] for ln in open(d / "train_log.jsonl")] == [1, 2, 3, 4]


def test_every_checkpoint_stores_the_log_state(env):
    d = finished(env, iters=2)
    for c in sorted((d / "checkpoints").iterdir()):
        st = torch.load(c, weights_only=True)
        assert set(st["logs"]) == {"train_log", "val_log"}
        data = (d / "train_log.jsonl").read_bytes()[:st["logs"]["train_log"]["bytes"]]
        assert ev_mod._state(data) == st["logs"]["train_log"]


def test_dual_run_p7_window_is_the_exact_mean_of_the_per_iteration_values(env, monkeypatch):
    env.cfg["train"].update(log_every=1)
    env.cfg["pilot"]["collapse"]["window_iters"] = 2
    s1 = finished(env, "s1", iters=2)
    steps = []
    orig = trainer_mod.Trainer.train_step

    def step(self, *a, **k):
        out = orig(self, *a, **k)
        steps.append(dict(out))
        return out
    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)
    finished(env, "s2", iters=4, stage=2, arm="dual", snapshot=str(s1 / "final.pt"))
    p7 = record(env, "s2")["evidence"]["p7"]
    last = steps[-2:]
    assert p7["complete"] and p7["n_iters"] == 2 and (p7["first_iter"], p7["last_iter"]) == (3, 4)
    assert p7["d_f_loss_mean"] == math.fsum(s["d_f/loss"] for s in last) / 2
    assert p7["real_logit_mean"] == math.fsum(s["d_f/real_logit"] for s in last) / 2
    assert p7["fake_logit_mean"] == math.fsum(s["d_f/fake_logit"] for s in last) / 2
    ev = record(env, "s2")["evidence"]
    assert ev["snapshot_sha256"] == record(env, "s1")["final_pt_sha256"] and ev["lr"]["df"] == env.cfg["optim"]["lr_df"]
    assert ev["lambda_f"] == env.cfg["loss"]["lambda_f"] and ev["stage"] == 2 and ev["arm"] == "dual"


def test_stage2_refuses_a_snapshot_whose_stage1_logs_were_edited(env):
    s1 = finished(env, "s1", iters=2)
    _flip(s1 / "train_log.jsonl")
    with pytest.raises(SystemExit, match="Stage-1 evidence"):
        train_mod.train(args(env.tmp / "s2", iters=4, stage=2, arm="dual", snapshot=str(s1 / "final.pt")), env.cfg)
    assert not (env.tmp / "s2").exists()


def test_an_unrecorded_final_pt_is_set_aside_not_overwritten(env, monkeypatch):
    d = env.tmp / "r"
    orig = rec_mod.write_record

    def crash(*a, **k):
        raise Disconnect("disconnect before the record")
    monkeypatch.setattr(rec_mod, "write_record", crash)
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=2), env.cfg)
    first = (d / "final.pt").read_bytes()
    monkeypatch.setattr(rec_mod, "write_record", orig)
    train_mod.train(args(d, iters=2, resume="auto"), env.cfg)
    assert (d / "final.unrecorded.0.pt").read_bytes() == first
    assert ev_mod.verify_completed_run(record(env, "r"))[0] == []


# ----------------------------------------------------------------------------- validation integrity on resume
# Order at a validation iteration N: train-log entry -> checkpoint N (stores the log state) -> validation N.
# So the validation of N is never covered by checkpoint N; it is covered by the NEXT checkpoint.
def val_run(env, fake_val, stage, name="r"):
    """Run directory and args for a 4-iteration run of the given stage with validation every 2.
    Stage 2 starts from a finished Stage-1 run (also with validation, as the snapshot check requires)."""
    env.cfg["train"].update(val_every=2, ckpt_every=1, log_every=1)
    kw = {}
    if stage == 2:
        s1 = finished(env, "s1", iters=2)
        kw = dict(stage=2, arm="dual", snapshot=str(s1 / "final.pt"))
    return env.tmp / name, kw


def crash_after(env, monkeypatch, d, kw, steps_done):
    restore = crash_at(monkeypatch, steps_done + 1)
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=4, **kw), env.cfg)
    restore()


def official(d):
    return [json.loads(ln) for ln in open(d / "val_log.jsonl", "rb").read().splitlines()]


def assert_finished_with(env, d, name="r"):
    rec = record(env, name)
    assert ev_mod.verify_completed_run(rec)[0] == []
    off = official(d)
    assert [e["stage_iter"] for e in off] == [2, 4]                       # exactly one official entry each
    assert rec["evidence"]["validations"] == {str(e["stage_iter"]): e for e in off}
    return rec, off


@pytest.mark.parametrize("stage", [1, 2])
def test_a_validation_covered_by_the_checkpoint_is_kept_without_rerun(env, fake_val, monkeypatch, stage):
    d, kw = val_run(env, fake_val, stage)
    crash_after(env, monkeypatch, d, kw, 3)                 # checkpoint 3 covers the validation of 2
    covered = (d / "val_log.jsonl").read_bytes()
    calls = fake_val["calls"]
    train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
    assert fake_val["calls"] == calls + 1                    # only the validation of 4
    assert (d / "val_log.jsonl").read_bytes().startswith(covered)
    assert not list(d.glob("val_log.after_iter_*"))
    _, off = assert_finished_with(env, d)
    assert "redone_after_resume" not in off[0]


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("change", ["intact", "edited", "truncated", "malformed"])
def test_a_validation_written_after_the_checkpoint_is_archived_and_rerun(env, fake_val, monkeypatch, stage, change):
    d, kw = val_run(env, fake_val, stage)
    crash_after(env, monkeypatch, d, kw, 2)                 # checkpoint 2, then the validation of 2
    p = d / "val_log.jsonl"
    data = p.read_bytes()
    st = torch.load(d / "checkpoints/iter_0000002.pt", weights_only=True)
    head, line = data[:st["logs"]["val_log"]["bytes"]], data[st["logs"]["val_log"]["bytes"]:]
    assert json.loads(line)["stage_iter"] == 2               # the unprotected entry
    line = {"intact": line, "edited": line.replace(b'"lpips": 0.1', b'"lpips": 0.0'),
            "truncated": line[:-7], "malformed": b"{not json\n"}[change]
    assert change == "intact" or line != data[len(head):]
    p.write_bytes(head + line)
    calls = fake_val["calls"]
    train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
    assert (d / "val_log.after_iter_2.0.jsonl").read_bytes() == line      # preserved byte for byte
    assert fake_val["calls"] == calls + 2                                 # 2 run again, then 4
    rec, off = assert_finished_with(env, d)
    assert off[0]["redone_after_resume"] is True and off[0]["lpips"] == 0.1
    assert rec["evidence"]["validations"]["2"] == off[0]                  # the rerun, not the archived entry
    if stage == 1:     # a Stage-1 snapshot resumed this way is accepted by Stage 2 (same evidence rules)
        env.cfg["train"].update(val_every=2)
        finished(env, "s2", iters=4, stage=2, arm="dual", snapshot=str(d / "final.pt"), stage1_iters=4)
        assert ev_mod.verify_completed_run(record(env, "s2"))[0] == []


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("change", ["edited", "truncated", "deleted"])
def test_a_covered_validation_that_was_changed_is_detected(env, fake_val, monkeypatch, stage, change):
    d, kw = val_run(env, fake_val, stage)
    crash_after(env, monkeypatch, d, kw, 3)
    p = d / "val_log.jsonl"
    data = p.read_bytes()
    if change == "edited":
        p.write_bytes(data.replace(b'"lpips": 0.1', b'"lpips": 0.0'))
    elif change == "truncated":
        p.write_bytes(data[:-3])
    else:
        p.unlink()
    with pytest.raises(SystemExit, match="val_log.jsonl.*marked failed"):
        train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
    assert ev_mod.failed_marker(str(d)) is not None and not (d / "final.pt").exists()


@pytest.mark.parametrize("stage", [1, 2])
def test_a_crash_during_validation_gives_one_official_result(env, fake_val, monkeypatch, stage):
    d, kw = val_run(env, fake_val, stage)
    fake_val["fail_on_call"] = fake_val["calls"] + 1         # the validation of 2 of this run
    with pytest.raises(Disconnect):
        train_mod.train(args(d, iters=4, **kw), env.cfg)
    assert not (d / "val_log.jsonl").exists() or official(d) == []     # nothing was logged
    fake_val["fail_on_call"] = None
    train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
    _, off = assert_finished_with(env, d)
    assert off[0]["redone_after_resume"] is True


@pytest.mark.parametrize("stage", [1, 2])
def test_repeated_resumes_never_duplicate_an_official_validation(env, fake_val, monkeypatch, stage):
    d, kw = val_run(env, fake_val, stage)
    crash_after(env, monkeypatch, d, kw, 2)                 # validation of 2 written, unprotected
    first = (d / "val_log.jsonl").read_bytes()
    for k in range(2):                                       # resume, rerun 2, crash before step 3 - twice
        restore = crash_at(monkeypatch, 1)
        with pytest.raises(Disconnect):
            train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
        restore()
        assert [e["stage_iter"] for e in official(d)] == [2]
    train_mod.train(args(d, iters=4, resume="auto", **kw), env.cfg)
    sides = sorted(x.name for x in d.glob("val_log.after_iter_2.*"))
    assert sides == ["val_log.after_iter_2.0.jsonl", "val_log.after_iter_2.1.jsonl", "val_log.after_iter_2.2.jsonl"]
    assert (d / "val_log.after_iter_2.0.jsonl").read_bytes() == first           # the original, byte for byte
    assert all(json.loads((d / x).read_bytes())["stage_iter"] == 2 for x in sides)
    assert_finished_with(env, d)
