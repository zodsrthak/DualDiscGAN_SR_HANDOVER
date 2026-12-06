import numpy as np
import pytest
import torch

from metrics import LPIPSMetric, psnr_y, radial_log_power, rse, ssim_y, tensor_to_uint8
from utils.imresize import imresize


def natural_like(h=160, w=192, seed=0):
    """Random image with a 1/f-ish spectrum (smooth + detail), uint8 RGB."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    amp = 1.0 / np.maximum(np.sqrt(fy ** 2 + fx ** 2), 1.0 / max(h, w))
    out = []
    for _ in range(3):
        ph = np.exp(2j * np.pi * rng.random((h, w)))
        ch = np.real(np.fft.ifft2(amp * ph))
        out.append((ch - ch.min()) / (ch.max() - ch.min()))
    return (np.stack(out, -1) * 255).round().astype(np.uint8)


def test_psnr_ssim_identity():
    x = natural_like()
    assert psnr_y(x, x) == float("inf")
    assert ssim_y(x, x) == pytest.approx(1.0)


def test_psnr_known_offset():
    a = np.full((40, 40, 3), 100, np.uint8)
    b = np.full((40, 40, 3), 110, np.uint8)
    d = 10 * (65.481 + 128.553 + 24.966) / 255.0  # studio-Y difference in 0..255 units
    assert psnr_y(a, b) == pytest.approx(10 * np.log10(255 ** 2 / d ** 2), rel=1e-9)


def test_shave_excludes_border():
    a = natural_like()
    b = a.copy()
    b[:4] = 0
    b[:, -4:] = 255
    assert psnr_y(a, b, border=4) == float("inf")
    assert psnr_y(a, b, border=0) < 40


def test_uint8_enforced():
    with pytest.raises(TypeError):
        psnr_y(np.zeros((20, 20, 3)), np.zeros((20, 20, 3)))


def test_rse_identity_and_signs():
    hr = natural_like()
    r0 = rse(hr, hr)
    assert r0["rse"] == 0 and r0["rse_hf"] == 0 and r0["rse_bias_hf"] == 0
    blurred = imresize(imresize(hr, 0.25), 4.0)              # removes HF power
    rb = rse(blurred, hr)
    assert rb["rse_bias_hf"] < -1.0 and rb["rse_hf"] > 1.0
    rng = np.random.default_rng(1)
    noisy = np.clip(hr.astype(int) + rng.normal(0, 12, hr.shape), 0, 255).round().astype(np.uint8)
    assert rse(noisy, hr)["rse_bias_hf"] > 0                 # adds HF power


def test_radial_bins_no_empty_bins_at_eval_sizes():
    # smallest eval size: BSD100 480x320 HR minus 4-px shave -> 312x472; spacing 1/312 < bin width 1/128
    L = radial_log_power(np.random.default_rng(0).random((312, 472)))
    assert L.shape == (64,) and not np.isnan(L).any()


def test_empty_bins_ignored_consistently():
    # 120 px: spacing 1/120 > bin width 1/128 -> first bin empty; must be NaN and skipped, not 0
    L = radial_log_power(np.random.default_rng(0).random((120, 120)))
    assert np.isnan(L[0]) and not np.isnan(L[1:]).any()
    a = natural_like(128, 128)
    b = natural_like(128, 128, seed=3)
    assert np.isfinite(rse(a[:120, :120].copy(), b[:120, :120].copy())["rse"])


def test_hf_band_starts_at_lr_nyquist():
    edges = np.linspace(0, 0.5, 65)
    assert edges[16] == pytest.approx(0.125)


def test_tensor_to_uint8_clamps_and_rounds():
    x = torch.tensor([[[-0.2, 0.5 / 255, 1.6 / 255, 1.3]]]).expand(3, 1, 4)
    out = tensor_to_uint8(x)
    assert out.dtype == np.uint8 and out[0, :, 0].tolist() == [0, 0, 2, 255]  # 0.5 rounds to even


def test_imresize_upsample_constant():
    c = np.full((10, 12, 3), 77, np.uint8)
    assert (imresize(c, 4.0) == 77).all() and imresize(c, 4.0).shape == (40, 48, 3)


def test_lpips_identity_and_order():
    lp = LPIPSMetric("alex")
    hr = natural_like(96, 96)
    assert lp(hr, hr) == pytest.approx(0.0, abs=1e-6)
    blurred = imresize(imresize(hr, 0.25), 4.0)
    slight = imresize(imresize(hr, 0.5), 2.0)
    assert lp(blurred, hr) > lp(slight, hr) > 0
