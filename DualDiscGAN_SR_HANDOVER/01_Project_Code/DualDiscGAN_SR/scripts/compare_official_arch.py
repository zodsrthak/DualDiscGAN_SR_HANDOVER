"""Phase 2 audit: our RRDBNet vs the authors' RRDBNet_arch.py with the SAME init weights.

Needs a clone of github.com/xinntao/ESRGAN (not vendored; its path is an argument):
    git clone https://github.com/xinntao/ESRGAN /tmp/esrgan
    python scripts/compare_official_arch.py --official /tmp/esrgan
Compares outputs (fp32, CPU, deterministic) on random LR tensors and on 3 DIV2K val LR crops.
Writes results/phase2/official_arch_compare.json; exit 1 if any output differs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_generator, load_verified_init  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, help="path to a clone of xinntao/ESRGAN")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/phase2/official_arch_compare.json")
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    cfg = load_config(a.config)
    ckpt = cfg["generator"]["init_checkpoint"]
    arch_py = os.path.join(a.official, "RRDBNet_arch.py")
    spec = importlib.util.spec_from_file_location("official_arch", arch_py)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    ref = off.RRDBNet(3, 3, 64, 23, gc=32)
    ref.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    ours = build_generator(cfg)
    load_verified_init(ours, ckpt)
    ref.eval(), ours.eval()
    inputs = {f"rand_{i}": torch.rand(1, 3, 32 + 8 * i, 40, generator=torch.Generator().manual_seed(i)) for i in range(3)}
    lr_dir = os.path.join(cfg["paths"]["data_root"],
                          "DIV2K/DIV2K_valid_LR_bicubic/X4")
    for n in ("0801", "0850", "0900"):
        p = os.path.join(lr_dir, f"{n}x4.png")
        if os.path.exists(p):
            im = np.asarray(Image.open(p).convert("RGB"))[:64, :64]
            inputs[f"div2k_val_{n}_crop64"] = torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float() / 255
    res = {}
    with torch.no_grad():
        for k, x in inputs.items():
            y_ref, y_ours = ref(x), ours(x)
            res[k] = {"shape": list(y_ours.shape), "max_abs_diff": float((y_ref - y_ours).abs().max())}
            print(k, res[k], flush=True)
    try:
        commit = subprocess.check_output(["git", "-C", a.official, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    rec = {"official_repo": "github.com/xinntao/ESRGAN", "official_commit": commit,
           "official_arch_sha256": hashlib.sha256(open(arch_py, "rb").read()).hexdigest(),
           "ckpt": ckpt, "comparisons": res,
           "all_identical": all(r["max_abs_diff"] == 0.0 for r in res.values()), "env": env_info()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)
    print("all identical:", rec["all_identical"])
    sys.exit(0 if rec["all_identical"] else 1)


if __name__ == "__main__":
    main()
