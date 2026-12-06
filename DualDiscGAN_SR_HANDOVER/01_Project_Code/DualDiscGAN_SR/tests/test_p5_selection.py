"""Phase 5, Stage 5 group 3: pilot selection (pilot/selection.py) and the evidence anchor.

Synthetic CPU fixtures only: pilot run folders are written by hand (logs, final.pt with a synthetic
identity and the repository config, final.json, record), so no training, GPU or dataset is used.
Every git operation happens in a temporary repository; the real repository is never touched.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch

import pilot.records as rec_mod
import pilot.selection as sel
from pilot import evidence as ev_mod
from pilot.identity import identity_sha256, result_config, sha256_json
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CFG = load_config(os.path.join(REPO, "configs/default.yaml"))
COMMIT = "c" * 40
SOURCE = {"git_commit": COMMIT, "git_tracked_files_modified": False}
OK_P7 = (0.5, 1.0, -1.0)          # d_f loss, real logit, fake logit per iteration (not collapsed)
BAD_P7 = (0.01, 3.0, -2.0)        # loss < 0.05, gap 5 > 4


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True).stdout.decode().strip()


class Campaign:
    """A synthetic pilot: run folders, official records folder, decisions folder, evidence repository."""

    def __init__(self, tmp, monkeypatch):
        self.tmp = tmp
        self.records = tmp / "records"
        self.decisions = tmp / "decisions"
        monkeypatch.setitem(rec_mod.OFFICIAL_DIRS, "pilot", str(self.records))
        monkeypatch.setattr(sel, "DECISIONS_DIR", str(self.decisions))
        self.repo = tmp / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "test@example.invalid")
        git(self.repo, "config", "user.name", "test")
        (self.repo / "README").write_text("source\n")
        git(self.repo, "add", "README")
        git(self.repo, "commit", "-q", "-m", "source")
        self.wt = tmp / "evidence_wt"
        self.s1_sha = None

    # -- one run
    def run(self, run_id, stage=2, arm="baseline", lam=None, recovery=False, v2=(0.21, 1.0), v4=(0.20, 1.0),
            p7=OK_P7, snapshot=None, commit=COMMIT, modified=False, software="sw-1", sets=None, val_at=None,
            windows=None, anchor=True):
        d = self.tmp / "runs" / run_id
        d.mkdir(parents=True)
        cfg = copy.deepcopy(BASE_CFG)
        if arm in ("dual", "spectral_loss") and lam is not None:
            cfg["loss"]["lambda_f" if arm == "dual" else "lambda_fft"] = lam
        if recovery:
            cfg["optim"]["lr_df"] = 2.5e-5
        for k, v in (sets or {}).items():
            sec, key = k.split(".")
            cfg[sec][key] = v
        total = 2000 if stage == 1 else 4000
        n_val = cfg["train"]["val_limit"] or 100
        ident = {"version": 3,
                 "run": {"mode": "pilot", "stage": stage, "arm": arm, "recovery": recovery, "total_iters": total,
                         "limit_images": 200, "with_validation": True},
                 "config_sha256": sha256_json(result_config(cfg)), "preprocessing_sha256": "pre",
                 "model": {"arch_sha256": "arch", "init_checkpoint_sha256": "init" if stage == 1 else None},
                 "data": {"val_files": {f"{i:04d}": {"hr": "h", "lr": "l"} for i in range(801, 901)},
                          "train_files_sha256": "train"},
                 "code": {"files_sha256": "code-1"}, "software": {"torch": software},
                 "snapshot_sha256": None if stage == 1 else (snapshot or self.s1_sha), "report": {}}
        step = 100
        wins = windows or [(i + 1, i + step) for i in range(0, total, step)]
        with open(d / "train_log.jsonl", "w") as f:
            for a, b in wins:
                n = b - a + 1
                e = {"stage_iter": b, "n_iters": n, "g/total": 1.0,
                     "lr_factor": 1.0 if stage == 1 else ev_mod.lr_factor_at(b - 1, total, [0.5, 0.75], 0.5)}
                e["sums"] = ({k: v * n for k, v in zip(ev_mod.P7_KEYS, p7)} if arm == "dual" else {})
                f.write(json.dumps(e) + "\n")
        with open(d / "val_log.jsonl", "w") as f:
            for s in (val_at or ([2000] if stage == 1 else [2000, 4000])):
                lp, rse = v2 if s == 2000 and stage == 2 else v4
                f.write(json.dumps({"stage_iter": s, "lpips": lp, "rse_hf": rse, "psnr_y": 25.0, "num_images": n_val,
                                    "expected_images": n_val, "complete": True}) + "\n")
        meta = ev_mod.evidence_meta(cfg, ident, identity_sha256(ident), run_id, n_val)
        ev = ev_mod.build_evidence(str(d), meta)
        torch.save({"stage_iter": total, "global_offset": 0 if stage == 1 else 2000, "run_identity": ident,
                    "evidence": ev, "trainer": {"config": cfg}}, d / "final.pt")
        sha = hashlib.sha256((d / "final.pt").read_bytes()).hexdigest()
        (d / "final.json").write_text(json.dumps({"sha256": sha, "run_id": run_id, "run_identity_sha256":
                                                  identity_sha256(ident), "evidence_sha256": ev_mod.evidence_sha256(ev)}))
        rec = rec_mod.make_record(run_id, str(d), "pilot", stage, arm, total, sha, identity_sha256(ident),
                                  final_bytes=os.path.getsize(d / "final.pt"), evidence=ev)
        rec.update(git_commit=commit, git_tracked_files_modified=modified)
        rec_mod.write_record(str(self.records), rec)
        if stage == 1:
            self.s1_sha = sha
        if anchor:
            self.anchor(run_id)
        return d

    def anchor(self, run_id):
        rec = rec_mod.read_record(str(self.records), run_id)
        return ev_mod.anchor_run(str(self.repo), str(self.wt), rec, str(self.records))

    def standard(self, dual=None, spectral=None):
        """Stage 1, baseline (LPIPS 0.200 -> threshold 0.205) and the six grid runs."""
        self.run("s1", stage=1)
        self.run("s2_baseline", v4=(0.200, 1.00))
        for lam, v4 in (dual or {0.002: (0.203, 0.90), 0.005: (0.204, 0.80), 0.02: (0.210, 0.70)}).items():
            p7 = BAD_P7 if isinstance(v4, tuple) and len(v4) == 3 else OK_P7
            self.run(f"s2_dual_lf{lam}", arm="dual", lam=lam, v4=v4[:2], p7=p7,
                     v2=(v4[0] - 0.01, v4[1] - 0.01) if len(v4) == 3 else (0.21, 1.0))
        for lam, v4 in (spectral or {0.01: (0.201, 0.95), 0.1: (0.202, 0.85), 1.0: (0.204, 0.75)}).items():
            self.run(f"s2_spectral_loss_lfft{lam}", arm="spectral_loss", lam=lam, v4=v4)

    def decide(self, source=SOURCE, write=True):
        return sel.decide(source, repo=str(self.repo), write=write)


@pytest.fixture
def camp(tmp_path, monkeypatch):
    return Campaign(tmp_path, monkeypatch)


def problems_of(dec):
    return "\n".join(dec["problems"])


# ----------------------------------------------------------------------------- valid selections
def test_valid_campaign_baseline_dual_and_spectral_loss(camp):
    camp.standard()
    dec, path = camp.decide()
    assert dec["problems"] == [] and dec["status"] == "NOT FINAL"          # spectral_loss widening pending
    assert dec["baseline"] == {"run_id": "s2_baseline", "lpips_4000": 0.2, "rse_hf_4000": 1.0,
                               "lpips_threshold": 0.2 + 0.005}
    d = dec["arms"]["dual"]                     # 0.02 is not non-inferior (0.210); 0.005 has the lower RSE_HF
    assert (d["selected_lambda"], d["status"], d["widening"]["authorized"]) == (0.005, "FINAL", False)
    assert d["rule"].startswith("P5: lowest RSE_HF")
    assert [r["qualifies"] for r in d["rows"]] == [True, True, False]
    s = dec["arms"]["spectral_loss"]            # all qualify; 1.0 lowest RSE_HF and at the upper edge
    assert (s["selected_lambda"], s["status"]) == (1.0, "NOT FINAL")
    assert s["widening"] == {"authorized": True, "arm": "spectral_loss", "lambda": 10.0, "step": 1,
                             "direction": "above", "reason": s["widening"]["reason"]}
    assert dec["authorizations"]["widening"] == [s["widening"]] and dec["authorizations"]["recovery_pending"] == []
    assert dec["evidence_branch"]["tip"] == ev_mod.anchor_tip(str(camp.repo))
    assert dec["source"] == SOURCE and {i["run_id"] for i in dec["inputs"]} == {
        "s1", "s2_baseline", "s2_dual_lf0.002", "s2_dual_lf0.005", "s2_dual_lf0.02",
        "s2_spectral_loss_lfft0.01", "s2_spectral_loss_lfft0.1", "s2_spectral_loss_lfft1.0"}
    for i in dec["inputs"]:
        rec = rec_mod.read_record(str(camp.records), i["run_id"])
        assert (i["evidence_sha256"], i["final_pt_sha256"], i["final_pt_bytes"]) == (
            rec["evidence_sha256"], rec["final_pt_sha256"], rec["final_pt_bytes"])
    assert os.path.basename(path) == hashlib.sha256(open(path, "rb").read()).hexdigest() + ".json"
    assert json.loads(open(path, "rb").read()) == dec


def test_lowest_lpips_fallback_and_the_edge_rule_apply_to_it(camp):
    camp.standard(dual={0.002: (0.206, 0.9), 0.005: (0.207, 0.8), 0.02: (0.208, 0.7)})   # none <= 0.205
    d = camp.decide(write=False)[0]["arms"]["dual"]
    assert d["rule"].startswith("P5 fallback") and d["selected_lambda"] == 0.002          # lowest LPIPS
    assert d["widening"]["authorized"] and (d["widening"]["lambda"], d["widening"]["step"]) == (0.001, 1)
    assert "fallback" in d["widening"]["reason"] and d["status"] == "NOT FINAL"


def test_a_run_exactly_at_the_lpips_threshold_qualifies_and_can_be_selected(camp):
    thr = 0.200 + 0.005                    # the threshold as computed from the logged baseline value
    camp.standard(dual={0.002: (0.199, 0.9), 0.005: (thr, 0.8), 0.02: (thr + 1e-12, 0.1)})
    d = camp.decide(write=False)[0]["arms"]["dual"]
    assert d["lpips_threshold"] == thr
    assert [r["qualifies"] for r in d["rows"]] == [True, True, False]      # inclusive; 1e-12 above is not
    assert d["selected_lambda"] == 0.005                                    # only because the boundary is inclusive


def test_exact_ties_go_to_the_smaller_lambda(camp):
    camp.standard(dual={0.002: (0.199, 0.8), 0.005: (0.199, 0.8), 0.02: (0.210, 0.1)},
                  spectral={0.01: (0.300, 0.9), 0.1: (0.300, 0.8), 1.0: (0.300, 0.8)})
    dec = camp.decide(write=False)[0]
    assert dec["arms"]["dual"]["selected_lambda"] == 0.002                          # RSE_HF tie
    assert dec["arms"]["spectral_loss"]["selected_lambda"] == 0.01                  # fallback: LPIPS tie


# ----------------------------------------------------------------------------- P7 and recovery
def test_p7_conditions_are_exact_full_precision():
    def ev(loss, gap, v2, v4):
        return {"p7": {"d_f_loss_mean": loss, "logit_gap_mean": gap},
                "validations": {"2000": {"rse_hf": v2[0], "lpips": v2[1]}, "4000": {"rse_hf": v4[0], "lpips": v4[1]}}}
    assert sel.collapse(ev(0.049, 4.01, (1, 1), (1.0000001, 1)))["collapsed"]
    assert sel.collapse(ev(0.049, 4.01, (1, 1), (1, 1.0000001)))["collapsed"]
    assert not sel.collapse(ev(0.05, 4.01, (1, 1), (2, 2)))["collapsed"]      # loss not < 0.05
    assert not sel.collapse(ev(0.049, 4.0, (1, 1), (2, 2)))["collapsed"]      # gap not > 4
    assert not sel.collapse(ev(0.049, 4.01, (1, 1), (1, 1)))["collapsed"]     # equal is not worse
    assert not sel.collapse(ev(0.049, 4.01, (1, 1), (0.5, 0.5)))["collapsed"]


def test_recovery_pending_blocks_dual_selection_and_widening(camp):
    camp.standard(dual={0.002: (0.203, 0.9), 0.005: (0.204, 0.8), 0.02: (0.204, 0.7, "collapsed")})
    dec = camp.decide(write=False)[0]
    d = dec["arms"]["dual"]
    assert d["status"] == "NOT FINAL" and d["selected_lambda"] is None and d["widening"] is None
    assert [p["lambda_f"] for p in d["pending_recovery"]] == [0.02]
    assert dec["authorizations"]["recovery_pending"][0]["original_run_id"] == "s2_dual_lf0.02"
    assert dec["authorizations"]["recovery_pending"][0]["reason"]["collapsed"] is True
    assert all(w["arm"] != "dual" for w in dec["authorizations"]["widening"])
    assert dec["status"] == "NOT FINAL"


def test_collapsed_runs_still_count_for_the_grid_edge(camp):
    # 0.02 collapsed AND its recovery collapsed -> excluded, but it was tried: 0.005 is not at the edge
    camp.standard(dual={0.002: (0.203, 0.9), 0.005: (0.204, 0.8), 0.02: (0.204, 0.7, "collapsed")})
    camp.run("s2_dual_lf0.02_recovery", arm="dual", lam=0.02, recovery=True, p7=BAD_P7, v2=(0.19, 0.6), v4=(0.204, 0.7))
    d = camp.decide(write=False)[0]["arms"]["dual"]
    assert d["rows"][2]["status"].startswith("excluded")
    assert d["selected_lambda"] == 0.005 and d["status"] == "FINAL"
    assert d["widening"] == {"authorized": False, "reason": "selected λ is not at an edge of the λ values tried"}


def test_a_recovery_run_that_did_not_collapse_represents_its_lambda_with_a_deviation(camp):
    camp.standard(dual={0.002: (0.203, 0.9), 0.005: (0.204, 0.8), 0.02: (0.204, 0.7, "collapsed")})
    camp.run("s2_dual_lf0.02_recovery", arm="dual", lam=0.02, recovery=True, v4=(0.204, 0.6))
    dec = camp.decide(write=False)[0]
    d = dec["arms"]["dual"]
    assert d["selected_run_id"] == "s2_dual_lf0.02_recovery" and d["selected_lambda"] == 0.02
    assert d["widening"]["authorized"] and d["widening"]["lambda"] == 0.05      # 0.02 is the upper edge
    assert dec["deviations"] and "recovery run" in dec["deviations"][0]


def test_recovery_runs_do_not_count_as_widening_runs(camp):
    camp.standard(dual={0.002: (0.203, 0.9), 0.005: (0.204, 0.8), 0.02: (0.204, 0.95, "collapsed")})
    camp.run("s2_dual_lf0.02_recovery", arm="dual", lam=0.02, recovery=True, v4=(0.204, 0.95))
    camp.run("s2_dual_lf0.001", arm="dual", lam=0.001, v4=(0.204, 0.5))             # widening step 1
    d = camp.decide(write=False)[0]["arms"]["dual"]
    assert d["selected_lambda"] == 0.001                                           # lower edge again
    assert d["widening"]["authorized"] and (d["widening"]["lambda"], d["widening"]["step"]) == (0.0005, 2)


def test_a_recovery_run_without_a_collapsed_original_is_refused(camp):
    camp.standard()
    camp.run("s2_dual_lf0.005_recovery", arm="dual", lam=0.005, recovery=True)
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "without a collapsed original" in problems_of(dec)


# ----------------------------------------------------------------------------- widening limits
def test_widening_stops_after_two_extra_runs_per_arm(camp):
    camp.standard()
    camp.run("s2_spectral_loss_lfft10.0", arm="spectral_loss", lam=10.0, v4=(0.204, 0.70))
    camp.run("s2_spectral_loss_lfft0.001", arm="spectral_loss", lam=0.001, v4=(0.204, 0.90))
    s = camp.decide(write=False)[0]["arms"]["spectral_loss"]
    assert s["selected_lambda"] == 10.0 and s["status"] == "FINAL"        # at the edge, 100 left, but 2 extra runs
    assert not s["widening"]["authorized"] and "maximum 2" in s["widening"]["reason"]


def test_widening_stops_when_no_predefined_value_is_left(camp):
    camp.standard()
    camp.run("s2_spectral_loss_lfft10.0", arm="spectral_loss", lam=10.0, v4=(0.204, 0.70))
    camp.run("s2_spectral_loss_lfft100.0", arm="spectral_loss", lam=100.0, v4=(0.204, 0.60))
    s = camp.decide(write=False)[0]["arms"]["spectral_loss"]
    assert s["selected_lambda"] == 100.0 and s["status"] == "FINAL"
    assert not s["widening"]["authorized"] and "no predefined value is left" in s["widening"]["reason"]


def test_widening_values_out_of_order_or_too_many_are_refused(camp):
    camp.standard()
    camp.run("s2_spectral_loss_lfft100.0", arm="spectral_loss", lam=100.0, v4=(0.204, 0.60))   # step 2 without 10
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "without step 1" in problems_of(dec)


def test_missing_grid_run_or_baseline_is_not_final(camp):
    camp.run("s1", stage=1)
    camp.run("s2_dual_lf0.002", arm="dual", lam=0.002)
    dec = camp.decide(write=False)[0]
    assert dec["problems"] == [] and dec["status"] == "NOT FINAL"
    assert "baseline run missing" in dec["arms"]["dual"]["reasons"][0]
    camp.run("s2_baseline")
    d = camp.decide(write=False)[0]["arms"]["dual"]
    assert d["status"] == "NOT FINAL" and "grid runs missing" in d["reasons"][0] and d["widening"] is None


# ----------------------------------------------------------------------------- fail-closed verification
@pytest.mark.parametrize("case,match", [
    ("no_val_2000", "need exactly 2000 and 4000"),
    ("val_images_50", "50 validation images, not 100"),
    ("p7_incomplete", "P7 window incomplete"),
    ("stage1_snapshot", "is not the pilot Stage-1 final.pt"),
    ("software", "identity differs from the Stage-1 run in software.torch"),
    ("source_commit", "different source commits"),
    ("modified_tree", "modified tracked files = True"),
    ("smoke_values", "not approved"),
])
def test_an_invalid_run_refuses_the_whole_decision(camp, case, match):
    camp.standard()
    kw = {"no_val_2000": dict(val_at=[4000], sets={"train.val_every": 4000}),
          "val_images_50": dict(sets={"train.val_limit": 50}),
          "p7_incomplete": dict(windows=[(1, 2900)] + [(2901, 3100)] + [(i + 1, i + 100) for i in range(3100, 4000, 100)]),
          "stage1_snapshot": dict(snapshot="f" * 64),
          "software": dict(software="sw-2"),
          "source_commit": dict(commit="d" * 40),
          "modified_tree": dict(modified=True),
          "smoke_values": dict(sets={"train.log_every": 5})}[case]
    camp.run("s2_extra_" + case, arm="dual", lam=0.05, **kw)
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED", dec["status"]
    assert match in problems_of(dec), problems_of(dec)
    assert dec["arms"] is None and dec["authorizations"] == {"widening": [], "recovery_pending": []}


def test_a_missing_4000_validation_refuses_the_decision(camp):
    camp.standard()
    p = camp.tmp / "runs/s2_spectral_loss_lfft0.1/val_log.jsonl"
    p.write_text(p.read_text().splitlines()[0] + "\n")           # the 4,000 validation is gone
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED"
    assert "s2_spectral_loss_lfft0.1: logs: val_log holds validations at [2000], expected exactly [2000, 4000]" \
        in problems_of(dec)


def test_a_run_without_its_final_validation_cannot_even_produce_evidence(camp):
    camp.run("s1", stage=1)
    with pytest.raises(ev_mod.EvidenceError, match="expected exactly \\[2000, 4000\\]"):
        camp.run("s2_baseline", val_at=[2000])


@pytest.mark.parametrize("change,match", [
    ("train_log", "evidence rebuilt|logs:"),
    ("val_log", "evidence rebuilt|logs:"),
    ("final_pt_missing", "is not available"),
    ("final_pt_replaced", "final.pt \\("),
    ("record_edited", "differs from its anchored copy"),
])
def test_modified_or_missing_evidence_refuses_the_decision(camp, change, match):
    camp.standard()
    d = camp.tmp / "runs/s2_dual_lf0.005"
    if change in ("train_log", "val_log"):
        p = d / f"{change}.jsonl"
        p.write_text(p.read_text().replace("0.204", "0.203") if change == "val_log" else
                     p.read_text().replace('"g/total": 1.0', '"g/total": 1.5', 1))
    elif change == "final_pt_missing":
        (d / "final.pt").unlink()
    elif change == "final_pt_replaced":
        (d / "final.pt").write_bytes((camp.tmp / "runs/s2_baseline/final.pt").read_bytes())
    else:
        p = camp.records / "s2_dual_lf0.005.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), completed_utc="2026-01-01T00:00:00Z"), indent=2))
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and any(__import__("re").search(match, x) for x in dec["problems"]), dec["problems"]


def test_duplicate_and_conflicting_runs_are_refused(camp):
    camp.standard()
    camp.run("s2_dual_lf0.005_again", arm="dual", lam=0.005)
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "duplicate / conflicting runs for arm dual λ 0.005" in problems_of(dec)


def test_a_record_whose_name_is_not_its_run_id_is_refused(camp):
    camp.standard()
    (camp.records / "renamed.json").write_bytes((camp.records / "s2_baseline.json").read_bytes())
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "!= file name" in problems_of(dec)


def test_two_stage1_runs_are_refused(camp):
    camp.standard()
    camp.run("s1b", stage=1)
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "2 verified pilot Stage-1 runs" in problems_of(dec)


def test_the_decisions_source_revision_must_be_the_runs_clean_commit(camp):
    camp.standard()
    for src, match in (({"git_commit": "e" * 40, "git_tracked_files_modified": False}, "is not the runs' commit"),
                       ({"git_commit": COMMIT, "git_tracked_files_modified": True}, "is not a clean commit")):
        dec = camp.decide(source=src, write=False)[0]
        assert dec["status"] == "REFUSED" and match in problems_of(dec)


# ----------------------------------------------------------------------------- anchor
def test_selection_refuses_inputs_that_are_not_anchored_or_differ_from_the_anchor(camp):
    camp.standard()
    camp.run("s2_dual_lf0.001", arm="dual", lam=0.001, anchor=False)       # verified, but not anchored
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "is not anchored" in problems_of(dec)
    camp.anchor("s2_dual_lf0.001")
    assert camp.decide(write=False)[0]["problems"] == []
    fj = camp.tmp / "runs/s2_baseline/final.json"            # same values, other bytes: verify passes ...
    fj.write_text(json.dumps(json.loads(fj.read_text()), indent=4))
    assert ev_mod.verify_completed_run(rec_mod.read_record(str(camp.records), "s2_baseline"))[0] == []
    dec = camp.decide(write=False)[0]                         # ... the anchor does not
    assert dec["status"] == "REFUSED" and "differs from its anchored copy runs/s2_baseline/final.json" in problems_of(dec)


def test_selection_refuses_without_an_evidence_branch(camp):
    camp.run("s1", stage=1, anchor=False)
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED" and "does not exist" in problems_of(dec)


def test_anchor_is_append_only_and_refuses_conflicts(camp):
    camp.run("s1", stage=1)
    tip = ev_mod.anchor_tip(str(camp.repo))
    assert camp.anchor("s1") == (tip, [])                                 # identical again: nothing new
    files = git(camp.repo, "ls-tree", "-r", "--name-only", tip).split("\n")
    assert files == ["runs/s1/ANCHOR.json", "runs/s1/final.json", "runs/s1/record.json",
                     "runs/s1/train_log.jsonl", "runs/s1/val_log.jsonl"]
    assert not [f for f in files if f.endswith(".pt")]
    manifest = json.loads(git(camp.repo, "show", f"{tip}:runs/s1/ANCHOR.json"))
    assert manifest["source_commit"] == COMMIT and manifest["final_pt_sha256"] == camp.s1_sha
    assert manifest["files"]["runs/s1/train_log.jsonl"]["sha256"] == hashlib.sha256(
        (camp.tmp / "runs/s1/train_log.jsonl").read_bytes()).hexdigest()
    msg = git(camp.repo, "log", "-1", "--format=%B", tip)
    assert "evidence: run s1" in msg and f"source commit: {COMMIT}" in msg and "runs/s1/val_log.jsonl" in msg
    # the source branch and its working tree are untouched; the evidence branch is an orphan
    assert git(camp.repo, "rev-parse", "--abbrev-ref", "HEAD") != ev_mod.EVIDENCE_BRANCH
    assert git(camp.repo, "status", "--porcelain") == ""
    assert git(camp.repo, "rev-list", "--count", tip) == "1"
    with pytest.raises(ev_mod.AnchorError, match="different content"):
        ev_mod.anchor_files(str(camp.repo), str(camp.wt), {"runs/s1/final.json": b"{}"}, "x")
    with pytest.raises(ev_mod.AnchorError, match="checkpoints are never anchored"):
        ev_mod.anchor_files(str(camp.repo), str(camp.wt), {"runs/s1/final.pt": b"x"}, "x")
    assert ev_mod.anchor_tip(str(camp.repo)) == tip and ev_mod.verify_anchor_history(str(camp.repo)) == []


@pytest.mark.parametrize("how", ["modify", "delete", "rename", "add_checkpoint"])
def test_history_rewrites_in_the_evidence_branch_are_detected(camp, how):
    camp.standard()
    wt = str(camp.wt)
    if how == "modify":
        open(os.path.join(wt, "runs/s1/val_log.jsonl"), "a").write("{}\n")
    elif how == "delete":
        git(wt, "rm", "-q", "runs/s1/val_log.jsonl")
    elif how == "rename":
        git(wt, "mv", "runs/s1/val_log.jsonl", "runs/s1/val.jsonl")
    else:
        open(os.path.join(wt, "runs/s1/final.pt"), "wb").write(b"x")
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "tamper")
    problems = ev_mod.verify_anchor_history(str(camp.repo))
    assert problems and ("not append-only" in problems[0] or "adds a checkpoint" in problems[0])
    dec = camp.decide(write=False)[0]
    assert dec["status"] == "REFUSED"
    with pytest.raises(ev_mod.AnchorError, match="not append-only"):
        camp.run("s2_dual_lf0.001", arm="dual", lam=0.001)


def test_anchor_refuses_a_run_that_does_not_verify(camp):
    d = camp.run("s1", stage=1, anchor=False)
    (d / "final.pt").unlink()
    with pytest.raises(ev_mod.AnchorError, match="does not verify"):
        camp.anchor("s1")
    assert ev_mod.anchor_tip(str(camp.repo)) is None


def test_the_command_line_interface(camp):
    camp.run("s1", stage=1, anchor=False)
    cli = [sys.executable, os.path.join(REPO, "scripts/anchor_evidence.py"), "--repo", str(camp.repo),
           "--worktree", str(camp.wt)]
    env = dict(os.environ, PYTHONPATH=REPO)
    r = subprocess.run(cli + ["run", "s1", "--records-dir", str(camp.records)], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "added 5 file(s)" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(cli + ["run", "s1", "--records-dir", str(camp.records)], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "already anchored" in r.stdout
    r = subprocess.run(cli + ["verify"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "valid" in r.stdout


# ----------------------------------------------------------------------------- decision records
def test_decisions_are_reproducible_immutable_and_anchorable(camp):
    camp.standard()
    dec, path = camp.decide()
    again, path2 = camp.decide()
    assert path2 == path and again == dec                             # same inputs -> the same file
    assert sel.verify_decision_file(path)
    commit, added = ev_mod.anchor_decision(str(camp.repo), str(camp.wt), path)
    assert added == [f"decisions/{os.path.basename(path)}"]
    # the decision names the tip it was computed from (before the decision itself was anchored)
    assert dec["evidence_branch"]["tip"] == git(camp.repo, "rev-parse", f"{commit}^")
    original = open(path, "rb").read()
    open(path, "wb").write(original.replace(b'"FINAL"', b'"final"'))  # tampered
    assert not sel.verify_decision_file(path)
    with pytest.raises(sel.SelectionError, match="NOT overwritten"):
        sel.write_decision(dec, str(camp.decisions))
    with pytest.raises(ev_mod.AnchorError, match="not a content-hash named decision"):
        ev_mod.anchor_decision(str(camp.repo), str(camp.wt), path)
    assert len(os.listdir(camp.decisions)) == 1


def test_a_refused_decision_is_recorded_too_and_names_every_problem(camp):
    camp.standard()
    (camp.tmp / "runs/s2_baseline/final.pt").unlink()
    dec, path = camp.decide()
    assert dec["status"] == "REFUSED" and os.path.exists(path)
    assert dec["arms"] is None and any("s2_baseline" in p for p in dec["problems"])


def test_decision_inputs_and_rules_are_recorded(camp):
    camp.standard()
    dec = camp.decide(write=False)[0]
    assert dec["rules"]["lpips_margin"] == 0.005 and dec["rules"]["max_extra_runs_per_arm"] == 2
    assert dec["rules"]["widen"]["dual"] == {"below": [0.001, 0.0005], "above": [0.05, 0.1]}
    assert dec["rules"]["widen"]["spectral_loss"] == {"below": [0.001, 0.0001], "above": [10.0, 100.0]}
    assert dec["rules"]["collapse"] == {"window_iters": 1000, "max_df_loss": 0.05, "min_logit_gap": 4.0}
    entry = next(i for i in dec["inputs"] if i["run_id"] == "s2_dual_lf0.02")
    assert entry["kind"] == "normal" and entry["lambda"] == 0.02 and entry["lr_df"] == 5e-5
    assert entry["record_sha256"] == hashlib.sha256((camp.records / "s2_dual_lf0.02.json").read_bytes()).hexdigest()
