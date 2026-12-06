"""Losses and the ONE shared spectral transform.

spectral_map(rgb) is used identically for real HR and generated SR, by D_f (dual arm) and by
L_spec (spectral-loss arm):
    rgb_to_y_full -> x255 -> symmetric 2D Hann window -> torch.fft.fft2 (complex, norm='ortho',
    float32, autocast DISABLED) -> fftshift -> m = sqrt(re^2 + im^2 + 1e-12) -> s = log(1 + m)
    -> (s - mu) / max(sigma, 1e-6)
mu and sigma are frozen GLOBAL scalars (scripts/compute_spectral_stats.py); no per-image
normalisation.
"""
import hashlib
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.color import rgb_to_y_full, to_vgg

EPS_MAG = 1e-12
SIGMA_FLOOR = 1e-6


# ----------------------------------------------------------------------------- spectral map
_WINDOWS = {}


def hann2d(h: int, w: int, device) -> torch.Tensor:
    key = (h, w, str(device))
    if key not in _WINDOWS:
        wy = torch.hann_window(h, periodic=False, dtype=torch.float32, device=device)
        wx = torch.hann_window(w, periodic=False, dtype=torch.float32, device=device)
        _WINDOWS[key] = torch.outer(wy, wx)
    return _WINDOWS[key]


def log_magnitude(rgb: torch.Tensor) -> torch.Tensor:
    """Unnormalised s = log(1 + |fftshift(fft2(hann * 255*Y))|), shape (B,1,H,W), float32.
    Always computed in float32 with autocast disabled, whatever the caller's autocast state."""
    dev_type = rgb.device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        y = rgb_to_y_full(rgb.float()) * 255.0
        y = y * hann2d(y.shape[-2], y.shape[-1], y.device)
        f = torch.fft.fft2(y, norm="ortho")
        f = torch.fft.fftshift(f, dim=(-2, -1))
        m = torch.sqrt(f.real ** 2 + f.imag ** 2 + EPS_MAG)  # eps INSIDE the sqrt: finite grads at 0
        return torch.log1p(m)


def spectral_map(rgb: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    with torch.autocast(device_type=rgb.device.type, enabled=False):
        return (log_magnitude(rgb) - mu) / max(float(sigma), SIGMA_FLOOR)


def load_spectral_stats(path: str, verify: bool = True) -> dict:
    """Load frozen {mu, sigma, seed, ...}; verify the stored content hash."""
    with open(path) as f:
        st = json.load(f)
    if verify and stats_hash(st) != st["hash"]:
        raise RuntimeError(f"spectral stats hash mismatch in {path}")
    return st


def stats_hash(st: dict) -> str:
    core = {k: st[k] for k in ("mu", "sigma", "seed", "num_crops", "crop_size", "crops_sha256")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- GAN losses
def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """mean(relu(1 - D(real))) + mean(relu(1 + D(fake))); mean over batch (and patches)."""
    return F.relu(1.0 - real_logits.float()).mean() + F.relu(1.0 + fake_logits.float()).mean()


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.float().mean()


# ----------------------------------------------------------------------------- content losses
def l1_loss(sr, hr):
    return (sr.float() - hr.float()).abs().mean()


class VGGLoss(nn.Module):
    """L1 distance between VGG-19 conv5_4 features (BEFORE the ReLU) of to_vgg(SR) and to_vgg(HR).
    torchvision VGG-19 IMAGENET1K_V1 weights (SHA-256 pinned, loaded with weights_only=True by
    utils/pretrained.py), frozen, eval mode."""

    CONV5_4 = 34  # index of conv5_4 in torchvision vgg19().features; features[:35] ends with it

    def __init__(self, weights="IMAGENET1K_V1"):
        super().__init__()
        from utils.pretrained import vgg19_imagenet
        if weights != "IMAGENET1K_V1":
            raise ValueError(f"VGGLoss supports only the pinned IMAGENET1K_V1 weights, not {weights!r}")
        feats = vgg19_imagenet().features[: self.CONV5_4 + 1]
        assert isinstance(feats[-1], nn.Conv2d) and feats[-1].out_channels == 512
        self.features = feats.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):  # always eval
        return super().train(False)

    def forward(self, sr, hr):
        f_sr = self.features(to_vgg(sr))
        with torch.no_grad():
            f_hr = self.features(to_vgg(hr))
        return (f_sr.float() - f_hr.float()).abs().mean()


def spectral_l1_loss(sr, hr, mu, sigma):
    """L_spec = mean |spectral_map(SR) - spectral_map(HR)| over batch and all frequency bins."""
    with torch.no_grad():
        t = spectral_map(hr, mu, sigma)
    return (spectral_map(sr, mu, sigma) - t).abs().mean()
