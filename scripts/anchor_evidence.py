"""Append verified pilot evidence to the evidence branch (Phase 5, Stage 5 group 3).

The logic is in pilot/evidence.py; this is the operational interface. It only ever ADDS files to the
orphan branch `phase5-pilot-evidence` through a separate git worktree (default: a sibling folder of the
repository, never inside it); the source branch and its working tree are not touched. Checkpoints are
never anchored (their SHA-256 and size are in the records and the manifests).

    python scripts/anchor_evidence.py run <run-id>            # a completed pilot run (verified first)
    python scripts/anchor_evidence.py decision <decision.json> # a selection decision (content-hash named)
    python scripts/anchor_evidence.py verify                   # the branch is append-only, has no *.pt

Every call prints the resulting evidence commit (or that nothing was new). Report each commit hash to
the owner, who keeps it outside the repository.

Owner approval (2026-12-06): automatic evidence commits are part of the pilot procedure ONLY once the
pilot itself is authorized; this script must not be run on the real repository before that.
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from pilot import evidence, records  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO, help="repository holding the evidence branch (default: this one)")
    ap.add_argument("--worktree", default=None,
                    help="worktree of the evidence branch (default: <repo>/../<repo-name>-pilot-evidence)")
    ap.add_argument("--branch", default=evidence.EVIDENCE_BRANCH)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run_id")
    r.add_argument("--records-dir", default=None, help="default: the official pilot records folder")
    d = sub.add_parser("decision")
    d.add_argument("path")
    sub.add_parser("verify")
    a = ap.parse_args(argv)
    repo = os.path.abspath(a.repo)
    wt = a.worktree or os.path.join(os.path.dirname(repo), os.path.basename(repo) + "-pilot-evidence")
    try:
        if a.cmd == "verify":
            problems = evidence.verify_anchor_history(repo, a.branch)
            tip = evidence.anchor_tip(repo, a.branch)
            if problems:
                print("evidence branch NOT valid:\n  " + "\n  ".join(problems))
                return 1
            print(f"evidence branch {a.branch} valid (append-only, no checkpoints); tip {tip}")
            return 0
        if a.cmd == "run":
            rdir = a.records_dir or records.OFFICIAL_DIRS["pilot"]
            rec = records.read_record(rdir, a.run_id)
            if rec is None:
                print(f"no completed-run record {a.run_id!r} in {rdir}")
                return 1
            if rec.get("mode") != "pilot":
                print(f"run {a.run_id!r} is a {rec.get('mode')!r} run; only pilot evidence is anchored")
                return 1
            commit, added = evidence.anchor_run(repo, wt, rec, rdir, a.branch)
        else:
            commit, added = evidence.anchor_decision(repo, wt, a.path, a.branch)
    except (evidence.AnchorError, records.RecordError) as e:
        print(f"REFUSED: {e}")
        return 1
    print(f"evidence commit {commit}: " + (f"added {len(added)} file(s): " + ", ".join(added) if added
                                            else "already anchored, nothing new"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
