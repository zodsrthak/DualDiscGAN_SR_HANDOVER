import os
import sys

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.runinfo import load_config  # noqa: E402

REPO_RECORDS = os.path.join(REPO, "results", "phase5", "run_records")
REPO_SMOKE_RECORDS = os.path.join(REPO, "results", "phase5", "smoke_run_records")
REPO_DECISIONS = os.path.join(REPO, "results", "phase5", "pilot_decisions")


def _git_state():
    """Branches / refs and worktrees of the repository (an evidence branch must never appear in tests)."""
    import subprocess
    def out(*a):
        return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout
    return out("for-each-ref", "--format=%(refname) %(objectname)"), out("worktree", "list", "--porcelain")


def _listing(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else None


@pytest.fixture(autouse=True)
def _completed_run_records_never_in_the_repository(tmp_path_factory):
    """Every test: the default completed-run records folders (pilot and smoke) are pytest temporary
    folders (own MonkeyPatch, so a test's monkeypatch.undo() cannot remove them), and the
    repository's results/phase5/run_records/ and smoke_run_records/ must be exactly as before.
    Stage 5: the same for the pilot decisions folder (its default is a temporary folder too), and the
    repository's git refs and worktrees (no evidence branch or worktree is ever created by a test)."""
    import pilot.records as rec_mod
    import pilot.selection as sel_mod
    before = {d: _listing(d) for d in (REPO_RECORDS, REPO_SMOKE_RECORDS, REPO_DECISIONS)}
    git_before = _git_state()
    mp = pytest.MonkeyPatch()
    mp.setattr(rec_mod, "DEFAULT_DIR", str(tmp_path_factory.mktemp("default_records")))
    mp.setattr(rec_mod, "SMOKE_DEFAULT_DIR", str(tmp_path_factory.mktemp("default_smoke_records")))
    mp.setattr(sel_mod, "DECISIONS_DIR", str(tmp_path_factory.mktemp("default_decisions")))
    try:
        yield
    finally:
        mp.undo()
    for d, listing in before.items():
        assert _listing(d) == listing, f"a test changed {d}"
    assert _git_state() == git_before, "a test changed the repository's git refs or worktrees"


def box_down(hr: np.ndarray, s: int) -> np.ndarray:
    """Exact s x s block mean (float). Used to make synthetic LR whose alignment is checkable."""
    h, w = hr.shape[0] // s * s, hr.shape[1] // s * s
    return hr[:h, :w].astype(np.float64).reshape(h // s, s, w // s, s, 3).mean(axis=(1, 3))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    """DIV2K-like layout with 6 random images. HR sizes are NOT multiples of 4 (tests the crop);
    LR = 4x4 block mean of the mod-4 HR, rounded. HR pixels are multiples of 16 within each 4x4
    block-constant offset so that the block mean is an exact integer -> exact alignment checks."""
    root = tmp_path_factory.mktemp("data")
    hr_dir = root / "DIV2K/DIV2K_train_HR"
    lr_dir = root / "DIV2K/DIV2K_train_LR_bicubic/X4"
    hr_dir.mkdir(parents=True)
    lr_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    sizes = [(203, 157), (160, 160), (131, 250), (144, 199), (175, 175), (300, 133)]
    for i, (h, w) in enumerate(sizes):
        # each 4x4 block sums to a multiple of 16 -> integer block mean
        hr = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)
        h4, w4 = h // 4 * 4, w // 4 * 4
        blk = hr[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4, 3).astype(np.int64)
        fix = (blk.sum(axis=(1, 3)) % 16)  # subtract the remainder from the top-left pixel
        tl = blk[:, 0, :, 0, :] - fix
        neg = tl < 0
        tl[neg] += 16  # if that would go negative, add (16 - rem) instead
        blk[:, 0, :, 0, :] = tl
        hr[:h4, :w4] = blk.reshape(h4, w4, 3).astype(np.uint8)
        lr = box_down(hr, 4)
        assert np.allclose(lr, np.round(lr))
        Image.fromarray(hr).save(hr_dir / f"{i + 1:04d}.png")
        Image.fromarray(lr.astype(np.uint8)).save(lr_dir / f"{i + 1:04d}x4.png")
    return root


@pytest.fixture
def cfg(synth_root, tmp_path):
    c = load_config(os.path.join(REPO, "configs/default.yaml"))
    c["paths"]["data_root"] = str(synth_root)
    c["paths"]["cache_root"] = str(tmp_path / "npy")
    c["data"]["num_workers"] = 0
    c["data"]["effective_batch"] = 8
    c["data"]["microbatch"] = 4
    return c
