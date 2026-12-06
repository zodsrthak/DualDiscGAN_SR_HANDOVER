"""Evaluation metrics (locked protocol).

All functions take uint8 RGB images, HxWx3 numpy arrays (the output already clamped and rounded).
- PSNR / SSIM: studio-range Y (BT.601), 4-px border shave, data range 255, float64.
- LPIPS: AlexNet (lpips 0.1.4, version 0.1 weights), RGB mapped to [-1,1], same 4-px shave, fp32.
- RSE / RSE_HF / RSE_bias_HF: full-range Y in [0,1], 4-px shave, symmetric Hann window,
  P = |fft2(y_w)|^2 / sum(w^2) in float64, 64 radial bins over (0, 0.5] cycles/pixel.
- Haar HF energy error / bias: full-range Y in [0,1], 4-px shave, 2-level orthonormal 2D Haar
  transform; energy of the detail subbands of levels 1-2, an approximate, orientation-dependent
  high-frequency measure over a range broadly comparable to (not the same as) the RSE_HF radial
  band; error = |ln(E_SR / E_HR)|, bias = ln(E_SR / E_HR).
  Defined in docs/deviations.md D21 (the plan names this metric but gives no formula).
FID is not implemented.
"""
import cv2
import numpy as np
import torch

from utils.color import rgb_to_y_full, rgb_to_y_studio, to_lpips


def _y(img_u8: np.ndarray, kind: str) -> np.ndarray:
    x = torch.from_numpy(img_u8.astype(np.float64) / 255.0).permute(2, 0, 1)
    f = rgb_to_y_studio if kind == "studio" else rgb_to_y_full
    return f(x)[0].numpy()  # float64, HxW, in [0,1]


def shave(a: np.ndarray, s: int) -> np.ndarray:
    return a[s:-s, s:-s] if s > 0 else a


def check_pair(sr: np.ndarray, hr: np.ndarray):
    if sr.dtype != np.uint8 or hr.dtype != np.uint8:
        raise TypeError("metrics expect uint8 images (clamp + round first)")
    if sr.shape != hr.shape:
        raise ValueError(f"shape mismatch SR {sr.shape} vs HR {hr.shape}")


# ----------------------------------------------------------------------------- PSNR / SSIM
def psnr_y(sr, hr, border=4) -> float:
    check_pair(sr, hr)
    a, b = shave(_y(sr, "studio"), border) * 255.0, shave(_y(hr, "studio"), border) * 255.0
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse))


def _ssim_2d(a, b):
    """Wang et al. SSIM (11x11 Gaussian, sigma 1.5, K1=0.01, K2=0.03, L=255), 'valid' filtering
    (identical to the MATLAB reference / BasicSR)."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    w = np.outer(k, k.transpose())
    f = lambda x: cv2.filter2D(x, -1, w)[5:-5, 5:-5]  # noqa: E731
    mu1, mu2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))
    return float(m.mean())


def ssim_y(sr, hr, border=4) -> float:
    check_pair(sr, hr)
    a, b = shave(_y(sr, "studio"), border) * 255.0, shave(_y(hr, "studio"), border) * 255.0
    return _ssim_2d(a, b)


# ----------------------------------------------------------------------------- LPIPS
class LPIPSMetric:
    def __init__(self, net="alex", device="cpu"):
        from utils.pretrained import lpips_alex   # pinned weights, weights_only=True
        if net != "alex":
            raise ValueError(f"LPIPSMetric supports only the pinned 'alex' network, not {net!r}")
        self.fn = lpips_alex().to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, sr, hr, border=4) -> float:
        check_pair(sr, hr)
        t = lambda x: to_lpips(torch.from_numpy(shave(x, border).astype(np.float32) / 255.0)  # noqa: E731
                               .permute(2, 0, 1)[None].to(self.device))
        return float(self.fn(t(sr), t(hr)).item())


# ----------------------------------------------------------------------------- RSE
def radial_log_power(y: np.ndarray, num_bins=64, r_max=0.5, eps=1e-10):
    """y: HxW float64 in [0,1]. Returns L(k) = ln(mean P in bin k + eps), NaN for empty bins."""
    H, W = y.shape
    w = np.outer(np.hanning(H), np.hanning(W))  # symmetric Hann
    P = np.abs(np.fft.fft2(y * w)) ** 2 / np.sum(w ** 2)
    fy, fx = np.fft.fftfreq(H), np.fft.fftfreq(W)
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0.0, r_max, num_bins + 1)
    idx = np.digitize(r, edges, right=True)  # edges[i-1] < r <= edges[i]  -> i in 1..num_bins
    valid = (idx >= 1) & (idx <= num_bins)    # drops DC (r=0) and r > r_max
    sums = np.bincount(idx[valid] - 1, weights=P[valid], minlength=num_bins)
    counts = np.bincount(idx[valid] - 1, minlength=num_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log(sums / counts + eps)
    L[counts == 0] = np.nan
    return L


def rse(sr, hr, border=4, num_bins=64, hf_start=16, eps=1e-10, return_profiles=False) -> dict:
    """RSE, RSE_HF and RSE_bias_HF for one image pair (uint8 RGB).

    With return_profiles=True the result also holds the radial profiles:
      "profile_sr", "profile_hr": L(k) for each of the 64 bins (NaN = empty bin)
      "bin_edges": the 65 bin edges in cycles/pixel
    """
    check_pair(sr, hr)
    Ls = radial_log_power(shave(_y(sr, "full"), border), num_bins, 0.5, eps)
    Lh = radial_log_power(shave(_y(hr, "full"), border), num_bins, 0.5, eps)
    d = Ls - Lh  # same shapes -> identical empty bins, ignored consistently via nanmean
    result = {"rse": float(np.nanmean(np.abs(d))),
              "rse_hf": float(np.nanmean(np.abs(d[hf_start:]))),
              "rse_bias_hf": float(np.nanmean(d[hf_start:]))}
    if return_profiles:
        result["profile_sr"] = Ls
        result["profile_hr"] = Lh
        result["bin_edges"] = np.linspace(0.0, 0.5, num_bins + 1)
    return result


# ----------------------------------------------------------------------------- Haar HF energy
def haar_step(x: np.ndarray):
    """One level of the orthonormal 2D Haar transform. x: HxW with H, W even.
    Returns (LL, (horizontal, vertical, diagonal)) detail subbands, each (H/2)x(W/2).
    Orthonormal: the sum of squares of the 4 outputs equals the sum of squares of x."""
    a, b = x[0::2, 0::2], x[0::2, 1::2]   # top-left, top-right of each 2x2 block
    c, d = x[1::2, 0::2], x[1::2, 1::2]   # bottom-left, bottom-right
    ll = (a + b + c + d) / 2
    horizontal = (a + b - c - d) / 2      # change between rows
    vertical = (a - b + c - d) / 2        # change between columns
    diagonal = (a - b - c + d) / 2
    return ll, (horizontal, vertical, diagonal)


def haar_hf_energy(y: np.ndarray, levels=2):
    """y: HxW float. Returns a list with the detail energy of each level (level 1 first), each the
    sum of squared detail coefficients divided by the number of pixels used. The image is cropped
    at the bottom/right to a multiple of 2**levels first."""
    m = 2 ** levels
    H, W = (y.shape[0] // m) * m, (y.shape[1] // m) * m
    x = y[:H, :W].astype(np.float64)
    energies = []
    for _ in range(levels):
        x, details = haar_step(x)
        energies.append(sum(float(np.sum(t ** 2)) for t in details) / (H * W))
    return energies


def haar_hf_error_from_y(y_sr: np.ndarray, y_hr: np.ndarray, levels=2, eps=1e-10) -> dict:
    """Haar HF energy error and bias for two float Y images of the same shape."""
    e_sr, e_hr = haar_hf_energy(y_sr, levels), haar_hf_energy(y_hr, levels)
    bias = float(np.log((sum(e_sr) + eps) / (sum(e_hr) + eps)))
    return {"haar_hf_err": abs(bias), "haar_hf_bias": bias,
            "haar_energy_sr": e_sr, "haar_energy_hr": e_hr}


def haar_hf(sr, hr, border=4, levels=2, eps=1e-10, return_details=False) -> dict:
    """Haar HF energy error for one image pair (uint8 RGB).

    haar_hf_err  = |ln(E_SR / E_HR)|  (0 = same HF energy as HR; lower is better)
    haar_hf_bias = ln(E_SR / E_HR)    (<0: less HF energy than HR, e.g. blur; >0: more, e.g. noise)
    E = energy of the level-1 and level-2 Haar detail subbands per pixel.
    With return_details=True the per-level energies are returned too."""
    check_pair(sr, hr)
    r = haar_hf_error_from_y(shave(_y(sr, "full"), border), shave(_y(hr, "full"), border), levels, eps)
    if not return_details:
        r = {k: r[k] for k in ("haar_hf_err", "haar_hf_bias")}
    return r


# ----------------------------------------------------------------------------- helpers
def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    """(3,H,W) or (1,3,H,W) float in ~[0,1] -> HxWx3 uint8 (clamp, then round)."""
    if x.dim() == 4:
        x = x[0]
    return (x.detach().float().clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()
