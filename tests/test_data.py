import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from data import (PairedImageDataset, TrainCropDataset, build_train_dataset, make_train_loader,
                  train_pairs)


def _batches(cfg, start, n, **kw):
    return list(make_train_loader(cfg, start, n, **kw))


def test_shapes_and_ranges(cfg):
    for b in _batches(cfg, 0, 5):
        assert b["lr"].shape == (8, 3, 32, 32)
        assert b["hr"].shape == (8, 3, 128, 128)
        for key in ("lr", "hr"):
            assert b[key].dtype == torch.float32
            assert b[key].min() >= 0.0 and b[key].max() <= 1.0
        assert b["lr"].max() > 0.5 and b["lr"].min() < 0.5  # not accidentally all-zero / all-one


def test_exact_4x_alignment_with_augmentation(cfg):
    """Synthetic LR is the exact 4x4 block mean of HR, so for a correctly aligned crop
    avg_pool(HR crop) == LR crop exactly - including after flips / rotations."""
    seen_flags = set()
    for b in _batches(cfg, 0, 20):
        pooled = F.avg_pool2d(b["hr"] * 255.0, 4)
        assert torch.allclose(pooled, b["lr"] * 255.0, atol=1e-3)
        seen_flags.update(tuple(f.tolist()) for f in b["flags"])
    assert len(seen_flags) == 8  # all flip / rotation combinations exercised


def test_misaligned_crop_would_be_detected(cfg):
    """Guard against a vacuous alignment test: shifting the HR crop by one LR pixel breaks equality."""
    ds = build_train_dataset(cfg)
    hr, lr = ds.store.get(0)
    y, x = 5, 7
    lr_c = torch.tensor(np.asarray(lr[y:y + 32, x:x + 32]), dtype=torch.float32).permute(2, 0, 1)
    bad = torch.tensor(np.asarray(hr[4 * y + 4:4 * y + 132, 4 * x:4 * x + 128]),
                       dtype=torch.float32).permute(2, 0, 1)
    assert not torch.allclose(F.avg_pool2d(bad[None], 4)[0], lr_c, atol=1e-3)


def test_same_seed_same_batches_and_different_seed_differs(cfg):
    a, b = _batches(cfg, 0, 6), _batches(cfg, 0, 6)
    for x, y in zip(a, b):
        assert torch.equal(x["lr"], y["lr"]) and torch.equal(x["hr"], y["hr"])
    cfg2 = {**cfg, "seed": cfg["seed"] + 1}
    c = _batches(cfg2, 0, 6)
    assert not all(torch.equal(x["hr"], y["hr"]) for x, y in zip(a, c))


def test_resume_reproduces_stream(cfg):
    full = _batches(cfg, 0, 10)
    tail = _batches(cfg, 6, 4)  # as if resumed at iteration 6
    for x, y in zip(full[6:], tail):
        assert torch.equal(x["hr"], y["hr"]) and torch.equal(x["k"], y["k"])


def test_stream_independent_of_workers_and_cache(cfg):
    ref = _batches(cfg, 0, 5)
    multi = _batches(cfg, 0, 5, num_workers=2)
    cfg_nc = {**cfg, "data": {**cfg["data"], "use_npy_cache": False}}
    nocache = _batches(cfg_nc, 0, 5)
    for r, m, n in zip(ref, multi, nocache):
        assert torch.equal(r["hr"], m["hr"]) and torch.equal(r["hr"], n["hr"])


def test_stream_independent_of_microbatch(cfg):
    """The loader yields effective batches; microbatch only changes how the loop splits them."""
    a = _batches(cfg, 0, 3)
    cfg2 = {**cfg, "data": {**cfg["data"], "microbatch": 2}}
    b = _batches(cfg2, 0, 3)
    for x, y in zip(a, b):
        assert torch.equal(x["hr"], y["hr"])


def test_epoch_covers_every_image_once(cfg):
    ds = build_train_dataset(cfg)
    n = len(ds.pairs)
    for epoch in range(3):
        idx = sorted(ds.image_index(epoch * n + j) for j in range(n))
        assert idx == list(range(n))


def test_hr_cropped_to_4x_lr(cfg):
    ds = build_train_dataset(cfg)
    for i in range(len(ds.pairs)):
        hr, lr = ds.store.get(i)
        assert hr.shape[:2] == (lr.shape[0] * 4, lr.shape[1] * 4)


def test_inconsistent_sizes_rejected(cfg, tmp_path):
    from PIL import Image
    (tmp_path / "hr").mkdir()
    (tmp_path / "lr").mkdir()
    Image.fromarray(np.zeros((200, 200, 3), np.uint8)).save(tmp_path / "hr/a.png")
    Image.fromarray(np.zeros((40, 50, 3), np.uint8)).save(tmp_path / "lr/ax4.png")
    from data import pair_paths
    ds = TrainCropDataset(pair_paths(str(tmp_path / "hr"), str(tmp_path / "lr")), seed=0)
    with pytest.raises(ValueError):
        ds[0]


def test_paired_eval_dataset_mod4(cfg):
    root = cfg["paths"]["data_root"]
    ds = PairedImageDataset(os.path.join(root, "DIV2K/DIV2K_train_HR"),
                            os.path.join(root, "DIV2K/DIV2K_train_LR_bicubic/X4"))
    for i in range(len(ds)):
        s = ds[i]
        assert s["hr"].shape[1] % 4 == 0 and s["hr"].shape[2] % 4 == 0
        assert s["hr"].shape[1:] == (4 * s["lr"].shape[1], 4 * s["lr"].shape[2])


def test_pilot_limit(cfg):
    assert len(train_pairs(cfg, limit=3)) == 3
    assert [p[0] for p in train_pairs(cfg, limit=3)] == ["0001", "0002", "0003"]
