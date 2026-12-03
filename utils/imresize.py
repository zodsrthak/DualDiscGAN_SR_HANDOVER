"""MATLAB-compatible bicubic imresize (antialiasing ON when downscaling), pure NumPy.

Re-implementation of MATLAB's imresize(img, 1/scale, 'bicubic') following the published
algorithm (cubic kernel a=-0.5, kernel widened by the scale when downsampling, symmetric border
handling, separable: rows then columns). Used (a) to verify that the staged benchmark LR images are
standard MATLAB-bicubic x4 LR and (b) as the documented fallback LR generator.
"""
import numpy as np


def _cubic(x):
    ax = np.abs(x)
    ax2, ax3 = ax ** 2, ax ** 3
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _contributions(in_len, out_len, scale, antialias=True):
    kernel_width = 4.0
    if scale < 1 and antialias:
        kernel = lambda x: scale * _cubic(scale * x)  # noqa: E731
        kernel_width /= scale
    else:
        kernel = _cubic
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1 - 1 / scale)           # output pixel centre in input coords (1-based)
    left = np.floor(u - kernel_width / 2)
    p = int(np.ceil(kernel_width)) + 2
    idx = left[:, None] + np.arange(p)[None, :]     # 1-based candidate indices
    w = kernel(u[:, None] - idx)
    w = w / w.sum(axis=1, keepdims=True)
    # symmetric (mirror) padding, MATLAB style
    aux = np.concatenate([np.arange(in_len), np.arange(in_len - 1, -1, -1)])
    idx = aux[np.mod(idx - 1, aux.size).astype(np.int64)]
    keep = np.any(w != 0, axis=0)
    return w[:, keep], idx[:, keep]


def _resize_axis(img, axis, out_len, scale, antialias):
    w, idx = _contributions(img.shape[axis], out_len, scale, antialias)
    img = np.moveaxis(img, axis, 0)
    out = np.einsum("op,op...->o...", w, img[idx])
    return np.moveaxis(out, 0, axis)


def imresize(img: np.ndarray, scale: float, antialias: bool = True) -> np.ndarray:
    """img: HxW or HxWxC. uint8 input -> uint8 output (rounded, clipped, as MATLAB);
    float input -> float64 output (unclipped)."""
    is_uint8 = img.dtype == np.uint8
    x = img.astype(np.float64)
    h, w = x.shape[:2]
    oh, ow = int(np.ceil(h * scale)), int(np.ceil(w * scale))
    # MATLAB resizes the dimension with the smaller scale first; equal scales -> rows first
    x = _resize_axis(x, 0, oh, scale, antialias)
    x = _resize_axis(x, 1, ow, scale, antialias)
    if is_uint8:
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    return x
