"""Compile pretrained/INIT_RECORD.json from the files on disk and the Phase 2 result files.
Every number is read from disk; nothing is typed in by hand."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_generator, count_params, load_verified_init  # noqa: E402
from utils.checkpoint import sha256_file  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402

R = "results/phase2"


def summ(p):
    if not os.path.exists(p):
        return None
    s = json.load(open(p))["summary"]
    return {k: v for k, v in s.items()}


def main():
    cfg = load_config("configs/default.yaml")
    init = cfg["generator"]["init_checkpoint"]
    g = build_generator(cfg)
    report = load_verified_init(g, init)
    rec = {
        "init_checkpoint": {
            "path": init, "sha256": sha256_file(init), "bytes": os.path.getsize(init),
            "source": "official ESRGAN Google Drive folder 17VYV_SoZZesU6mbxz2dMAIccSSlqLecY "
                      "(linked from github.com/xinntao/ESRGAN), file id 1pJ_T-V1dpb1ewoEra1TGSWl5e6H7M4NN; "
                      "byte-identical mirror huggingface.co/kadirnar/RRDB_PSNR_x4",
            "type": "reconstruction-only (PSNR-oriented) RRDB x4; NOT GAN-trained",
            "trained_on_per_authors": "DF2K (DIV2K + Flickr2K), MATLAB bicubic kernel",
            "unknown": ["whether DIV2K val images were included", "whether BSD100/Urban100 were used",
                        "training crops / iterations / seed"],
            "input": "RGB, float in [0,1]", "input_order_verified": cfg["generator"]["init_input_order"],
            "output": "RGB, no output activation; clamp+round only at evaluation",
            "strict_load_report": report,
            "num_params": count_params(g),
            "read_only": not os.access(init, os.W_OK) or oct(os.stat(init).st_mode)[-3:] == "444",
        },
        "external_esrgan": {"path": cfg["generator"]["external_esrgan"],
                            "sha256": sha256_file(cfg["generator"]["external_esrgan"]),
                            "use": "evaluation row only (GAN-trained, externally trained)"},
        "div2k_val_full_100": {"bicubic": summ(f"{R}/val_bicubic/summary.json"),
                               "init_rgb": summ(f"{R}/val_init/summary.json")},
        "order_test_div2k_val_0801_0810": {"RGB": summ(f"{R}/order_RGB/summary.json"),
                                           "BGR": summ(f"{R}/order_BGR/summary.json")},
        "alignment_colour_check": json.load(open(f"{R}/verify_init/report.json"))
        if os.path.exists(f"{R}/verify_init/report.json") else None,
        "profile_generator": json.load(open(f"{R}/profile_generator.json"))
        if os.path.exists(f"{R}/profile_generator.json") else None,
        "env": env_info(),
    }
    b, i = rec["div2k_val_full_100"]["bicubic"], rec["div2k_val_full_100"]["init_rgb"]
    if b and i:
        rec["init_gain_over_bicubic_psnr_db"] = i["psnr_y"]["mean"] - b["psnr_y"]["mean"]
    with open("pretrained/INIT_RECORD.json", "w") as f:
        json.dump(rec, f, indent=2, default=str)
    print(json.dumps({k: rec[k] for k in ("div2k_val_full_100",)}, indent=1))
    print("gain (dB):", rec.get("init_gain_over_bicubic_psnr_db"))


if __name__ == "__main__":
    with torch.no_grad():
        main()
