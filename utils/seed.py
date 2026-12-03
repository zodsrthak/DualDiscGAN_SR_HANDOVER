"""Seeding helpers.

Data randomness is *counter based*: everything about global training sample k is derived from
(seed, k) alone, so the data stream is identical in every arm, for any microbatch size, and after
a resume, independent of worker count or process history.
"""
import os
import random

import numpy as np
import torch

# Stream tags keep independent random streams apart (arbitrary fixed constants).
_TAG_PERM = 0x5045524D   # "PERM": per-epoch image permutation
_TAG_SAMPLE = 0x53414D50  # "SAMP": per-sample crop + augmentation


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def rng_for(seed: int, *keys: int) -> np.random.Generator:
    """Independent numpy Generator for the key tuple (seed, *keys)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), *map(int, keys)])))


def epoch_permutation(seed: int, epoch: int, n: int) -> np.ndarray:
    return rng_for(seed, _TAG_PERM, epoch).permutation(n)


def sample_rng(seed: int, k: int) -> np.random.Generator:
    return rng_for(seed, _TAG_SAMPLE, k)
