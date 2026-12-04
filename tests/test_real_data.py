"""Checks on the staged datasets (skipped when ./data has not been staged).

BSD100 / Urban100 files are NOT opened by default (Phase 5: the test sets stay untouched until the
final evaluation). Set DDGAN_CHECK_TEST_SET_FILES=1 to also check their counts, sizes and hashes.
"""
import csv
import hashlib
import os

import pytest
import torch
from PIL import Image

from data import eval_dataset, make_train_loader, pair_paths
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config(os.path.join(REPO, "configs/default.yaml"))
CFG["paths"]["data_root"] = os.path.join(REPO, "data")
CFG["paths"]["cache_root"] = os.path.join(REPO, "data/_npy")
ROOT = CFG["paths"]["data_root"]

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "DIV2K")), reason="data not staged")
CHECK_TEST_SETS = os.environ.get("DDGAN_CHECK_TEST_SET_FILES") == "1"
test_set_files = pytest.mark.skipif(not CHECK_TEST_SETS, reason="test-set files not opened "
                                    "(set DDGAN_CHECK_TEST_SET_FILES=1 to check BSD100/Urban100)")


def _size(p):
    with Image.open(p) as im:
        return im.size  # (W, H), header only


@pytest.mark.parametrize("which,n", [("div2k_train", 800), ("div2k_valid", 100),
                                     pytest.param("bsd100", 100, marks=test_set_files),
                                     pytest.param("urban100", 100, marks=test_set_files)])
def test_counts_and_4x_sizes(which, n):
    p = CFG["paths"]
    pairs = pair_paths(os.path.join(ROOT, p[f"{which}_hr"]), os.path.join(ROOT, p[f"{which}_lr"]))
    assert len(pairs) == n
    for _, hp, lp in pairs:
        (W, H), (w, h) = _size(hp), _size(lp)
        assert H - H % 4 == 4 * h and W - W % 4 == 4 * w, (hp, (W, H), (w, h))
        if which in ("bsd100", "urban100"):  # staged benchmark HR is already mod-4
            assert (H, W) == (4 * h, 4 * w)


def test_real_batch_shapes_ranges():
    cfg = {**CFG, "data": {**CFG["data"], "num_workers": 0}}
    b = next(iter(make_train_loader(cfg, 0, 1)))
    assert b["lr"].shape == (16, 3, 32, 32) and b["hr"].shape == (16, 3, 128, 128)
    assert 0 <= b["lr"].min() and b["hr"].max() <= 1


def test_eval_dataset_loads():
    s = eval_dataset(CFG, "div2k_valid")[0]
    assert s["hr"].shape[1:] == (4 * s["lr"].shape[1], 4 * s["lr"].shape[2])
    assert s["hr"].dtype == torch.float32


def test_manifest_sample():
    with open(os.path.join(ROOT, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    div2k = [r for r in rows if r["path"].startswith("DIV2K/")]
    assert len(div2k) == 1800                       # 800 + 100 HR, 800 + 100 LR
    if not CHECK_TEST_SETS:
        rows = div2k                                # never open a test-set file by default
    for r in rows[::400]:
        path = os.path.join(ROOT, r["path"])
        assert os.path.getsize(path) == int(r["size"])
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == r["sha256"]
