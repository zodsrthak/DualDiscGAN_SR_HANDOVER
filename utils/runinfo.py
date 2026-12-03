"""Record versions, hardware, command line and config for every run (reproducibility log)."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import torch
import yaml


def load_config(path: str, overrides=None) -> dict:
    """Load YAML config; overrides are 'a.b.c=value' strings (value parsed as YAML)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        if last not in node:
            raise KeyError(f"unknown config key: {key}")
        node[last] = yaml.safe_load(val)
    return cfg


def env_info() -> dict:
    info = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "argv": sys.argv,
    }
    for mod in ("torchvision", "numpy", "PIL", "cv2", "skimage", "scipy", "lpips", "yaml"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = None
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        info["git_commit"] = None
    return info


def write_run_info(run_dir: str, cfg: dict, extra: dict = None) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    rec = {"env": env_info(), **(extra or {})}
    with open(os.path.join(run_dir, "run_info.jsonl"), "a") as f:  # one line per (re)start
        f.write(json.dumps(rec) + "\n")
