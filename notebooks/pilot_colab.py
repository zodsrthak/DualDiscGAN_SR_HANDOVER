# %% [markdown]
# # DualDiscGAN_SR: Phase 5 pilot on a Colab T4
#
# **Before you start:**
# 1. Upload `DualDiscGAN_SR_code.zip` to Google Drive: `MyDrive/DualDiscGAN_SR/DualDiscGAN_SR_code.zip`.
# 2. Runtime → Change runtime type → **T4 GPU**.
# 3. Set `MODE` in the next cell: `"smoke"` (M8 dry run, about 20 iterations) or `"pilot"`.
# 4. Runtime → **Run all**, and authorize Google Drive when asked.
#
# - Only **DIV2K** is downloaded (train + val). BSD100 / Urban100 are never downloaded or opened.
# - Checkpoints and logs go to `MyDrive/DualDiscGAN_SR/runs/<mode>/` (safe across disconnects).
# - After a disconnect, just **Run all** again: finished runs are skipped (hash-checked), the current
#   run resumes from its last checkpoint.
# - The last cell writes the selection / measurement report to `MyDrive/DualDiscGAN_SR/results/phase5/`.

# %%
MODE = "smoke"          # "smoke" (M8 dry run) or "pilot"
ADD = []                # widening runs, e.g. ["dual:0.001"]  (only when pilot_select.py asks for them)
RECOVERY = []           # D_f-collapse reruns, e.g. [0.02]     (only when pilot_select.py asks for them)

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_COMMIT = "__FILL_AT_BUILD__"  # set by scripts/build_colab_bundle.py --notebook pilot
DRIVE = Path("/content/drive/MyDrive/DualDiscGAN_SR")
PROJ = Path("/content/DualDiscGAN_SR")
RUNS = DRIVE / "runs"
assert MODE in ("smoke", "pilot"), MODE


def run(cmd, cwd=PROJ):
    """Run a command, show its output, stop the notebook if it fails."""
    print("$", " ".join(map(str, cmd)), flush=True)
    rc = subprocess.call([str(c) for c in cmd], cwd=cwd)
    if rc != 0:
        raise SystemExit(f"FAILED (exit code {rc}): {' '.join(map(str, cmd))}")


# %%
# ---- 1. GPU must be a T4 ------------------------------------------------------------------
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print(smi)
if "T4" not in smi:
    raise SystemExit("No T4 GPU: Runtime > Change runtime type > T4 GPU, then Run all again.")

# %%
# ---- 2. Drive, ZIP commit check, extract the code to local disk ----------------------------
from google.colab import drive  # noqa: E402
drive.mount("/content/drive")
zip_path = DRIVE / "DualDiscGAN_SR_code.zip"
with zipfile.ZipFile(zip_path) as z:
    commit = z.comment.decode().strip()
    if EXPECTED_COMMIT.startswith("__") or commit != EXPECTED_COMMIT:
        raise SystemExit(f"ZIP commit {commit} != notebook commit {EXPECTED_COMMIT}: upload the matching ZIP")
    marker = PROJ / ".zip_commit"
    if not PROJ.exists():
        z.extractall(PROJ)
        marker.write_text(commit)
    elif not marker.exists() or marker.read_text() != commit:
        raise SystemExit("/content/DualDiscGAN_SR holds a different code version: Runtime > Disconnect and "
                         "delete runtime, then Run all again")
print("code commit", commit)

# %%
# ---- 3. dependencies (pinned) -----------------------------------------------------------------
run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__, "
                           "torch.cuda.get_device_name(0))"])

# %%
# ---- 4. data: DIV2K only (no test sets), pretrained init with SHA-256 check --------------------
run(["bash", "scripts/stage_data.sh", "--div2k-only"])
assert not (PROJ / "data" / "benchmark").exists(), "test sets must not be staged for the pilot"
run(["bash", "scripts/fetch_pretrained.sh"])

# %%
# ---- 5. quick tests on this machine (test-set files are not opened) -----------------------------
run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-m", "not slow"])

# %%
# ---- 6. run the pilot (or the smoke run). Safe to re-run after a disconnect. --------------------
cmd = [sys.executable, "scripts/run_pilot.py", "--mode", MODE, "--runs-root", RUNS, "--code-commit", commit]
if ADD:
    cmd += ["--add", *ADD]
if RECOVERY:
    cmd += ["--recovery", *map(str, RECOVERY)]
run(cmd)

# %%
# ---- 7. selection / measurement report (DIV2K val numbers only) -------------------------------
out = DRIVE / "results" / "phase5" / f"{MODE}_selection"
out.parent.mkdir(parents=True, exist_ok=True)
run([sys.executable, "scripts/pilot_select.py", "--runs-root", RUNS, "--mode", MODE, "--out", out])
print("report:", f"{out}.md")
