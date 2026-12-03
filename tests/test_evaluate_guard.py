import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_test_sets_refused_without_frozen_analysis_plan():
    for ds in ("bsd100", "urban100"):
        r = subprocess.run([sys.executable, "evaluate.py", "--method", "bicubic", "--dataset", ds,
                            "--out", "/tmp/should_not_exist", "--no-lpips"],
                           cwd=REPO, capture_output=True, text=True)
        assert r.returncode != 0 and "Refusing to evaluate a TEST set" in (r.stderr + r.stdout)
