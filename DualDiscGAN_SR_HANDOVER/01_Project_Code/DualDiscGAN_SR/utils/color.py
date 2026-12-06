"""Colour / range adapters. All inputs are float RGB in [0, 1] with channels at dim -3
(i.e. shape (..., 3, H, W)). Outputs keep the leading dims; Y outputs have shape (..., 1, H, W).
"""
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rgb(x: torch.Tensor):
    if x.shape[-3] != 3:
        raise ValueError(f"expected 3 channels at dim -3, got shape {tuple(x.shape)}")
    return x[..., 0:1, :, :], x[..., 1:2, :, :], x[..., 2:3, :, :]


def to_vgg(x: torch.Tensor) -> torch.Tensor:
    """[0,1] RGB -> ImageNet-normalised input for torchvision VGG-19."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean) / std


def to_lpips(x: torch.Tensor) -> torch.Tensor:
    """[0,1] -> [-1,1] (the range the `lpips` package expects)."""
    return x * 2.0 - 1.0


def rgb_to_y_studio(x: torch.Tensor) -> torch.Tensor:
    """ITU-R BT.601 studio-range luma, as in MATLAB rgb2ycbcr; result in [16/255, 235/255].
    Used for PSNR / SSIM only."""
    r, g, b = _rgb(x)
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def rgb_to_y_full(x: torch.Tensor) -> torch.Tensor:
    """Full-range luma 0.299R + 0.587G + 0.114B in [0,1]. Used for FFT, RSE and spectral loss."""
    r, g, b = _rgb(x)
    return 0.299 * r + 0.587 * g + 0.114 * b
