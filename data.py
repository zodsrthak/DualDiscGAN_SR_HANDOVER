"""Datasets for 4x SR.

Training: TrainCropDataset is indexed by the GLOBAL sample index k (k = iteration * effective_batch + j).
Everything about sample k (which image, crop origin, flips, rotation) is a pure function of
(seed, k), so the data stream is identical in every arm and after --resume, whatever the
microbatch size or number of workers.

Evaluation: PairedImageDataset returns whole images (HR cropped bottom/right to a multiple of 4).
"""
import os
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from utils.seed import epoch_permutation, sample_rng

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ----------------------------------------------------------------------------- I/O
def read_rgb(path: str) -> np.ndarray:
    """uint8 HxWx3 RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HWC -> float32 CHW in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255.0)


def mod_crop(img: np.ndarray, scale: int) -> np.ndarray:
    """Crop bottom/right so H and W are multiples of scale."""
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


def list_images(d: str):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def _lr_key(stem: str, scale: int) -> str:
    # DIV2K LR: 0001x4 ; benchmark LR is renamed to the HR stem during staging
    suffix = f"x{scale}"
    return stem[: -len(suffix)] if stem.lower().endswith(suffix) else stem


def pair_paths(hr_dir: str, lr_dir: str, scale: int = 4):
    """Match HR and LR files by stem. Returns list of (name, hr_path, lr_path), sorted by name."""
    hr = {os.path.splitext(os.path.basename(p))[0]: p for p in list_images(hr_dir)}
    lr = {_lr_key(os.path.splitext(os.path.basename(p))[0], scale): p for p in list_images(lr_dir)}
    missing = sorted(set(hr) ^ set(lr))
    if missing:
        raise RuntimeError(f"HR/LR mismatch in {hr_dir} vs {lr_dir}: {missing[:10]}")
    return [(k, hr[k], lr[k]) for k in sorted(hr)]


def align_hr_to_lr(hr: np.ndarray, lr: np.ndarray, scale: int) -> np.ndarray:
    """Crop HR bottom/right to exactly scale * LR size; error if sizes are inconsistent."""
    H, W = lr.shape[0] * scale, lr.shape[1] * scale
    if not (H <= hr.shape[0] < H + scale and W <= hr.shape[1] < W + scale):
        raise ValueError(f"HR {hr.shape[:2]} inconsistent with LR {lr.shape[:2]} x{scale}")
    return hr[:H, :W]


# ----------------------------------------------------------------------------- training
class _ImageCache:
    """Loads an (HR, LR) pair as uint8 arrays. With npy caching the decoded arrays are written once
    to cache_dir and then memory-mapped, so random crops of 2K images cost microseconds."""

    def __init__(self, pairs, scale: int, cache_dir: str = None):
        self.pairs, self.scale, self.cache_dir = pairs, scale, cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _npy(self, name, kind, loader):
        p = os.path.join(self.cache_dir, f"{name}_{kind}.npy")
        if not os.path.exists(p):
            arr = loader()
            tmp = f"{p}.{os.getpid()}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, p)  # atomic; safe if several workers race
        return np.load(p, mmap_mode="r")

    def ensure_all(self):
        for i in range(len(self.pairs)):
            self.get(i)

    def get(self, i):
        name, hp, lp = self.pairs[i]
        if not self.cache_dir:
            lr = read_rgb(lp)
            return align_hr_to_lr(read_rgb(hp), lr, self.scale), lr
        lr = self._npy(name, "lr", lambda: read_rgb(lp))
        hr = self._npy(name, "hr", lambda: align_hr_to_lr(read_rgb(hp), read_rgb(lp), self.scale))
        return hr, lr


def augment_pair(lr: np.ndarray, hr: np.ndarray, hflip: bool, vflip: bool, rot90: bool):
    """Identical dihedral transform on both images (HWC). rot90 = transpose of H and W, which with
    the two flips generates all 8 flip/90-degree-rotation combinations."""
    if hflip:
        lr, hr = lr[:, ::-1], hr[:, ::-1]
    if vflip:
        lr, hr = lr[::-1], hr[::-1]
    if rot90:
        lr, hr = lr.transpose(1, 0, 2), hr.transpose(1, 0, 2)
    return lr, hr


class TrainCropDataset(Dataset):
    def __init__(self, pairs, seed: int, lr_crop: int = 32, scale: int = 4,
                 augment: bool = True, cache_dir: str = None):
        if not pairs:
            raise ValueError("no training images")
        self.pairs, self.seed, self.lc, self.scale, self.augment = pairs, seed, lr_crop, scale, augment
        self.store = _ImageCache(pairs, scale, cache_dir)

    def __len__(self):  # nominal; the sampler supplies global indices
        return len(self.pairs)

    @lru_cache(maxsize=4)
    def _perm(self, epoch: int):
        return epoch_permutation(self.seed, epoch, len(self.pairs))

    def sample_spec(self, k: int, lr_hw):
        """Pure function of (seed, k): crop origin (LR coords) and augmentation flags."""
        rng = sample_rng(self.seed, k)
        h, w = lr_hw
        if h < self.lc or w < self.lc:
            raise ValueError(f"LR image {h}x{w} smaller than crop {self.lc}")
        y = int(rng.integers(0, h - self.lc + 1))
        x = int(rng.integers(0, w - self.lc + 1))
        flags = (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
        return y, x, (flags if self.augment else (False, False, False))

    def image_index(self, k: int) -> int:
        n = len(self.pairs)
        return int(self._perm(k // n)[k % n])

    def __getitem__(self, k: int):
        k = int(k)
        idx = self.image_index(k)
        hr, lr = self.store.get(idx)
        y, x, flags = self.sample_spec(k, lr.shape[:2])
        s, lc = self.scale, self.lc
        lr_c = np.asarray(lr[y:y + lc, x:x + lc])
        hr_c = np.asarray(hr[s * y:s * (y + lc), s * x:s * (x + lc)])  # HR origin = 4 x LR origin
        lr_c, hr_c = augment_pair(lr_c, hr_c, *flags)
        return {"lr": to_tensor(lr_c), "hr": to_tensor(hr_c), "k": k, "img": idx,
                "origin": torch.tensor([y, x]), "flags": torch.tensor(flags)}


class IterationBatchSampler(Sampler):
    """Yields, for iterations start_iter .. start_iter+num_iters-1, the list of global sample
    indices [it*B, ..., it*B+B-1]. Resuming at iteration i reproduces the exact same stream."""

    def __init__(self, batch_size: int, start_iter: int, num_iters: int):
        self.B, self.start, self.n = batch_size, start_iter, num_iters

    def __iter__(self):
        for it in range(self.start, self.start + self.n):
            yield list(range(it * self.B, (it + 1) * self.B))

    def __len__(self):
        return self.n


def train_pairs(cfg: dict, limit: int = None):
    root, p = cfg["paths"]["data_root"], cfg["paths"]
    pairs = pair_paths(os.path.join(root, p["div2k_train_hr"]), os.path.join(root, p["div2k_train_lr"]),
                       cfg["scale"])
    return pairs[:limit] if limit else pairs


def build_train_dataset(cfg: dict, limit: int = None) -> TrainCropDataset:
    d = cfg["data"]
    cache = os.path.join(cfg["paths"]["cache_root"], "div2k_train") if d["use_npy_cache"] else None
    return TrainCropDataset(train_pairs(cfg, limit), seed=cfg["seed"], lr_crop=d["lr_crop"],
                            scale=cfg["scale"], augment=d["augment"], cache_dir=cache)


def make_train_loader(cfg: dict, start_iter: int, num_iters: int, limit: int = None,
                      dataset: TrainCropDataset = None, num_workers: int = None) -> DataLoader:
    """One loader item = one EFFECTIVE batch (effective_batch samples); the training loop splits it
    into microbatches, so the sample stream does not depend on the microbatch size."""
    d = cfg["data"]
    if d["effective_batch"] % d["microbatch"]:
        raise ValueError("effective_batch must be a multiple of microbatch")
    ds = dataset or build_train_dataset(cfg, limit)
    nw = d["num_workers"] if num_workers is None else num_workers
    return DataLoader(ds, batch_sampler=IterationBatchSampler(d["effective_batch"], start_iter, num_iters),
                      num_workers=nw, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False, prefetch_factor=4 if nw > 0 else None)


# ----------------------------------------------------------------------------- evaluation
class PairedImageDataset(Dataset):
    """Whole images for validation / test. HR is cropped bottom/right to a multiple of `scale`
    and must then be exactly scale x LR."""

    def __init__(self, hr_dir: str, lr_dir: str, scale: int = 4):
        self.pairs, self.scale = pair_paths(hr_dir, lr_dir, scale), scale

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        name, hp, lp = self.pairs[i]
        hr, lr = mod_crop(read_rgb(hp), self.scale), read_rgb(lp)
        if hr.shape[:2] != (lr.shape[0] * self.scale, lr.shape[1] * self.scale):
            raise ValueError(f"{name}: HR {hr.shape[:2]} != {self.scale} x LR {lr.shape[:2]}")
        return {"name": name, "lr": to_tensor(lr), "hr": to_tensor(hr)}


def eval_dataset(cfg: dict, which: str) -> PairedImageDataset:
    """which in {'div2k_valid', 'bsd100', 'urban100'}."""
    root, p = cfg["paths"]["data_root"], cfg["paths"]
    return PairedImageDataset(os.path.join(root, p[f"{which}_hr"]), os.path.join(root, p[f"{which}_lr"]),
                              cfg["scale"])
