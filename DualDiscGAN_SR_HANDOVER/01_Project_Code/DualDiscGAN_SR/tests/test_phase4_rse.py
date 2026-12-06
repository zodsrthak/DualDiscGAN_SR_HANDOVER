"""Phase 4, item 4: RSE tests from the plan.

1. RSE(HR, HR) = 0.
2. Period-4 stripes (0.25 cycles/pixel) raise RSE_HF.
3. Blur gives a negative RSE_bias_HF.
4. (optional in the plan) On float, unquantized arrays: RSE(a*HR, HR) = 2|ln a|.
Also checks that rse() returns the radial profiles (item 3).
"""
import numpy as np
import pytest

from metrics import radial_log_power, rse
from tests.test_metrics import natural_like
from utils.imresize import imresize


def test_rse_of_hr_with_itself_is_zero():
    hr = natural_like()
    result = rse(hr, hr)
    assert result["rse"] == 0
    assert result["rse_hf"] == 0
    assert result["rse_bias_hf"] == 0


def test_period4_stripes_raise_rse_hf():
    hr = natural_like(160, 192)

    # vertical stripes with a period of 4 pixels: cos(2*pi*x/4) -> exactly 0.25 cycles/pixel
    x = np.arange(hr.shape[1])
    stripes = 20 * np.cos(2 * np.pi * x / 4)
    striped = hr.astype(float) + stripes[None, :, None]
    striped = np.clip(striped, 0, 255).round().astype(np.uint8)

    result = rse(striped, hr, return_profiles=True)
    assert result["rse_hf"] > 0.1          # HF error goes up (it is 0 for HR itself)
    assert result["rse_bias_hf"] > 0       # extra HF power, so the bias is positive

    # the largest change should be in the bin that holds 0.25 cycles/pixel (or its neighbour,
    # because the Hann window spreads the peak a little)
    diff = result["profile_sr"] - result["profile_hr"]
    peak_bin = int(np.nanargmax(diff))
    edges = result["bin_edges"]
    peak_freq = (edges[peak_bin] + edges[peak_bin + 1]) / 2
    assert abs(peak_freq - 0.25) <= 1 / 128    # bin width is 0.5 / 64 = 1/128


def test_blur_gives_negative_bias():
    hr = natural_like()
    blurred = imresize(imresize(hr, 0.25), 4.0)   # downscale then upscale = blur
    result = rse(blurred, hr)
    assert result["rse_bias_hf"] < 0               # less HF power than HR


@pytest.mark.parametrize("a", [0.5, 2.0, 1.3])
def test_scaled_float_image_gives_two_ln_a(a):
    # float image in [0, 1], never rounded to uint8
    rng = np.random.default_rng(0)
    y = rng.random((200, 240))

    L_scaled = radial_log_power(a * y)
    L_hr = radial_log_power(y)
    rse_value = np.nanmean(np.abs(L_scaled - L_hr))

    # power scales by a^2, so ln(power) moves by 2 ln a in every bin
    assert rse_value == pytest.approx(2 * abs(np.log(a)), abs=1e-6)


def test_profiles_are_returned():
    hr = natural_like()
    result = rse(hr, hr, return_profiles=True)
    assert result["profile_sr"].shape == (64,)
    assert result["profile_hr"].shape == (64,)
    assert result["bin_edges"].shape == (65,)
    assert result["bin_edges"][0] == 0 and result["bin_edges"][-1] == 0.5
    assert result["bin_edges"][16] == pytest.approx(0.125)   # HF band starts at the LR Nyquist
    # the scalar values are the same with or without profiles
    plain = rse(hr, imresize(imresize(hr, 0.25), 4.0))
    with_profiles = rse(hr, imresize(imresize(hr, 0.25), 4.0), return_profiles=True)
    for key in ("rse", "rse_hf", "rse_bias_hf"):
        assert plain[key] == with_profiles[key]
