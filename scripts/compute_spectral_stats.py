"""Compute the frozen global mu / sigma of s = log(1 + |FFT|) used by spectral_map().

2,000 fixed-seed 128x128 HR crops from DIV2K TRAIN (crop i: image and origin drawn from
rng(stats_seed, i); no augmentation). mu = mean and sigma = std over ALL crops and ALL frequency
bins (float64 accumulation). Saved with the seed, the crop list hash and a content hash.

Also plots the mean radial profile (raw s and normalised) with the across-crop std band, and checks
that the values are finite with non-zero variance in the high-frequency region (r >= 0.125 cyc/px).

    python scripts/compute_spectral_stats.py
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import _ImageCache, train_pairs  # noqa: E402
from losses import log_magnitude, stats_hash  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402
from utils.seed import rng_for  # noqa: E402


def crop_list(pairs, n, size, seed, store):
    out = []
    for i in range(n):
        rng = rng_for(seed, i)
        idx = int(rng.integers(0, len(pairs)))
        hr, _ = store.get(idx)
        y = int(rng.integers(0, hr.shape[0] - size + 1))
        x = int(rng.integers(0, hr.shape[1] - size + 1))
        out.append((pairs[idx][0], idx, y, x))
    return out


def radial_profile(s: np.ndarray, nbins=64):
    """s: (N,H,W) centred (fftshifted) maps -> per-crop radial means (N, nbins), radius in cyc/px."""
    H, W = s.shape[-2:]
    fy = (np.arange(H) - H // 2) / H
    fx = (np.arange(W) - W // 2) / W
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.digitize(r, edges, right=True)
    valid = (idx >= 1) & (idx <= nbins)
    prof = np.stack([np.bincount(idx[valid] - 1, weights=si[valid], minlength=nbins) for si in s])
    cnt = np.bincount(idx[valid] - 1, minlength=nbins)
    return prof / np.maximum(cnt, 1), edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fig", default="docs/figures/spectral_stats.png")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sc = cfg["spectral_map"]
    n, size, seed = sc["stats_num_crops"], cfg["data"]["hr_crop"], sc["stats_seed"]
    pairs = train_pairs(cfg)  # all 800 DIV2K TRAIN images
    store = _ImageCache(pairs, cfg["scale"], os.path.join(cfg["paths"]["cache_root"], "div2k_train")
                        if cfg["data"]["use_npy_cache"] else None)
    crops = crop_list(pairs, n, size, seed, store)
    crops_sha = hashlib.sha256(json.dumps(crops).encode()).hexdigest()

    s_all = np.empty((n, size, size), np.float32)
    for b in range(0, n, 100):
        batch = []
        for (_, idx, y, x) in crops[b:b + 100]:
            hr, _ = store.get(idx)
            batch.append(np.asarray(hr[y:y + size, x:x + size]))
        t = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
        s_all[b:b + len(batch)] = log_magnitude(t)[:, 0].numpy()
    s64 = s_all.astype(np.float64)
    mu, sigma = float(s64.mean()), float(s64.std())

    st = {"mu": mu, "sigma": sigma, "seed": seed, "num_crops": n, "crop_size": size,
          "crops_sha256": crops_sha, "source": "DIV2K train HR (800 images), no augmentation",
          "transform": "log1p(sqrt(re^2+im^2+1e-12)) of fftshift(fft2(hann_sym * 255*Y_full, norm=ortho))",
          "first_crops": crops[:5]}
    st["hash"] = stats_hash(st)

    # checks: finite, non-zero variance in HF region, normalised stats ~ (0,1)
    norm = (s64 - mu) / max(sigma, 1e-6)
    prof_raw, edges = radial_profile(s64)
    prof_norm, _ = radial_profile(norm)
    hf = edges[1:] > 0.125  # bins whose upper edge exceeds the LR Nyquist
    checks = {"all_finite": bool(np.isfinite(s64).all()),
              "normalised_mean": float(norm.mean()), "normalised_std": float(norm.std()),
              "hf_bins_min_across_crop_std": float(prof_norm[:, hf].std(0).min()),
              "hf_pixels_min_across_crop_std": float(norm[:, np.abs(np.fft.fftshift(np.fft.fftfreq(size)))[:, None].repeat(size, 1) >= 0.125].std(0).min()),
              "s_min": float(s64.min()), "s_max": float(s64.max())}
    checks["ok"] = checks["all_finite"] and checks["hf_bins_min_across_crop_std"] > 0 \
        and checks["hf_pixels_min_across_crop_std"] > 0
    st["checks"] = checks
    st["env"] = {k: v for k, v in env_info().items() if k in ("torch", "numpy", "python", "time_utc")}
    out = sc["stats_file"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(st, f, indent=2)
    print(json.dumps({k: st[k] for k in ("mu", "sigma", "seed", "num_crops", "crops_sha256", "hash", "checks")},
                     indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axi, p, title in ((ax[0], prof_raw, "raw s = log(1+|F|)"), (ax[1], prof_norm, "normalised (s-mu)/sigma")):
        m, sd = p.mean(0), p.std(0)
        axi.plot(rc, m, color="#2a6fdb", lw=2, label="mean over 2,000 crops")
        axi.fill_between(rc, m - sd, m + sd, color="#2a6fdb", alpha=0.2, label="±1 std across crops")
        axi.axvline(0.125, color="#c0392b", ls="--", lw=1, label="LR Nyquist 0.125")
        axi.set_xlabel("radial frequency (cycles/pixel)")
        axi.set_title(title)
        axi.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"spectral_map statistics: mu={mu:.4f}, sigma={sigma:.4f} (seed {seed})")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=120)
    print("saved", out, a.fig)
    if not checks["ok"]:
        raise SystemExit("spectral stats checks FAILED")


if __name__ == "__main__":
    main()
