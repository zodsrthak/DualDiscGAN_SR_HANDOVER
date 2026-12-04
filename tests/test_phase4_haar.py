"""Phase 4: Haar high-frequency energy error (definition in docs/deviations.md D21).

Sanity checks:
1. Identity: error 0 and bias 0.
2. The transform is orthonormal (energy is preserved) and matches an independent matrix version.
3. A constant image has no detail energy.
4. Frequency placement: a 2-pixel checkerboard (0.5 cycles/pixel) is all in level 1;
   period-4 stripes (0.25 cycles/pixel) are all in level 2; slow changes are in neither.
5. Blur (bicubic down + up) gives a negative bias; added noise gives a positive bias.
6. Scaling a float image by a gives error 2|ln a| (energy scales by a^2).
7. Odd sizes are cropped, not padded; the result does not depend on the image outside the crop.
"""
import numpy as np
import pytest

from metrics import haar_hf, haar_hf_energy, haar_hf_error_from_y, haar_step, rse
from tests.test_metrics import natural_like
from utils.imresize import imresize


def test_identity_is_zero():
    hr = natural_like()
    r = haar_hf(hr, hr)
    assert r["haar_hf_err"] == 0 and r["haar_hf_bias"] == 0


def haar_matrix(n):
    """Orthonormal 1D Haar step as an n x n matrix: first n/2 rows = averages, last n/2 = differences."""
    m = np.zeros((n, n))
    for i in range(n // 2):
        m[i, 2 * i] = m[i, 2 * i + 1] = 1 / np.sqrt(2)
        m[n // 2 + i, 2 * i], m[n // 2 + i, 2 * i + 1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    return m


def test_step_is_orthonormal_and_matches_matrix_version():
    x = np.random.default_rng(0).random((12, 16))
    ll, (h, v, d) = haar_step(x)
    total = sum(np.sum(t ** 2) for t in (ll, h, v, d))
    assert total == pytest.approx(np.sum(x ** 2), rel=1e-12)

    # independent reference: rows then columns with an explicit Haar matrix
    ref = haar_matrix(12) @ x @ haar_matrix(16).T
    assert np.allclose(ll, ref[:6, :8])     # low-low
    assert np.allclose(h, ref[6:, :8])      # difference between rows
    assert np.allclose(v, ref[:6, 8:])      # difference between columns
    assert np.allclose(d, ref[6:, 8:])      # both


def test_constant_image_has_no_detail_energy():
    assert haar_hf_energy(np.full((32, 40), 0.7)) == [0.0, 0.0]


def test_frequency_placement():
    y, x = np.mgrid[0:64, 0:64]
    checker = 0.5 + 0.25 * (-1.0) ** (x + y)                         # 0.5 cycles/pixel
    e1, e2 = haar_hf_energy(checker)
    assert e1 > 0 and e2 == pytest.approx(0, abs=1e-20)

    stripes = 0.5 + 0.25 * np.where(x % 4 < 2, 1.0, -1.0)            # period 4: 0.25 cycles/pixel
    e1, e2 = haar_hf_energy(stripes)
    assert e1 == pytest.approx(0, abs=1e-20) and e2 > 0

    # a linear ramp with slope s per pixel: Haar is not a sharp band filter, so a slow ramp still
    # leaves a small, exactly known detail energy: s^2/4 at level 1 and s^2 at level 2
    s = 1 / 63.0
    e1, e2 = haar_hf_energy(x * s)
    assert e1 == pytest.approx(s ** 2 / 4) and e2 == pytest.approx(s ** 2)


def test_blur_gives_negative_bias_noise_positive():
    hr = natural_like()
    blurred = imresize(imresize(hr, 0.25), 4.0)
    rb = haar_hf(blurred, hr)
    assert rb["haar_hf_bias"] < 0 and rb["haar_hf_err"] == -rb["haar_hf_bias"]
    # same direction as the spectral bias metric
    assert rse(blurred, hr)["rse_bias_hf"] < 0

    noise = np.random.default_rng(1).normal(0, 12, hr.shape)
    noisy = np.clip(hr + noise, 0, 255).round().astype(np.uint8)
    rn = haar_hf(noisy, hr)
    assert rn["haar_hf_bias"] > 0 and rn["haar_hf_err"] == rn["haar_hf_bias"]


@pytest.mark.parametrize("a", [0.5, 2.0, 1.3])
def test_scaled_float_image_gives_two_ln_a(a):
    y = np.random.default_rng(0).random((200, 240))
    r = haar_hf_error_from_y(a * y, y)
    # eps = 1e-10 in the ratio shifts the value by about eps / E (E ~ 0.03 here), far below 1e-7
    assert r["haar_hf_err"] == pytest.approx(2 * abs(np.log(a)), abs=1e-7)
    assert np.sign(r["haar_hf_bias"]) == np.sign(np.log(a))


def test_odd_size_is_cropped():
    y = np.random.default_rng(2).random((37, 45))
    cropped = y[:36, :44]                      # multiple of 4 for 2 levels
    assert haar_hf_energy(y) == haar_hf_energy(cropped)
    changed = y.copy()
    changed[36:, :] = 0                        # outside the crop
    changed[:, 44:] = 0
    assert haar_hf_energy(changed) == haar_hf_energy(y)


def test_details_and_uint8_check():
    hr = natural_like()
    r = haar_hf(hr, hr, return_details=True)
    assert len(r["haar_energy_sr"]) == 2 and r["haar_energy_sr"] == r["haar_energy_hr"]
    with pytest.raises(TypeError):
        haar_hf(hr.astype(np.float32), hr)
