"""Training entry point.

Phase 1 provides the run directory / config / resume plumbing and a data-pipeline check:

    python train.py --run-dir runs/datacheck --data-check 50            # fresh
    python train.py --run-dir runs/datacheck --data-check 50 --resume   # continues from latest ckpt

In --data-check mode each "iteration" draws one effective batch, appends a hash of it to
batches.log, and checkpoints atomically every train.ckpt_every iterations. Interrupting and
resuming must give exactly the same batches.log as an uninterrupted run.

The GAN training stages (Stage 1, Stage 2 arms) are added in later phases.
"""
import argparse
import hashlib
import os
import time

import torch

from data import build_train_dataset, make_train_loader
from utils.checkpoint import load_checkpoint, resolve_resume, save_training_state
from utils.runinfo import load_config, write_run_info
from utils.seed import seed_everything


def batch_hash(batch) -> str:
    h = hashlib.sha256()
    for key in ("lr", "hr"):
        h.update(batch[key].numpy().tobytes())
    return h.hexdigest()[:16]


def data_check(cfg, run_dir, total_iters, resume, limit):
    start = 0
    ck = resolve_resume(run_dir, resume)
    if ck:
        state = load_checkpoint(ck)
        start = state["iteration"]
        print(f"resumed from {ck} at iteration {start}")
        log_lines = open(os.path.join(run_dir, "batches.log")).read().splitlines()[:start]
        with open(os.path.join(run_dir, "batches.log"), "w") as f:  # drop lines past the checkpoint
            f.write("".join(l + "\n" for l in log_lines))
    elif os.path.exists(os.path.join(run_dir, "batches.log")):
        os.remove(os.path.join(run_dir, "batches.log"))
    write_run_info(run_dir, cfg, {"mode": "data_check", "start_iter": start, "resume_ckpt": ck})

    ds = build_train_dataset(cfg, limit)
    loader = make_train_loader(cfg, start, total_iters - start, dataset=ds)
    t0 = time.time()
    with open(os.path.join(run_dir, "batches.log"), "a") as log:
        for it, batch in enumerate(loader, start=start):
            assert batch["lr"].shape[1:] == (3, cfg["data"]["lr_crop"], cfg["data"]["lr_crop"])
            assert batch["hr"].shape[1:] == (3, cfg["data"]["hr_crop"], cfg["data"]["hr_crop"])
            log.write(f"{it} {batch_hash(batch)} {batch['k'][0].item()}\n")
            log.flush()
            done = it + 1
            if done % cfg["train"]["ckpt_every"] == 0 or done == total_iters:
                save_training_state(run_dir, done, {"config": cfg})
    dt = time.time() - t0
    n = total_iters - start
    print(f"data check: {n} iterations in {dt:.1f}s ({n / max(dt, 1e-9):.1f} it/s, "
          f"{n * cfg['data']['effective_batch'] / max(dt, 1e-9):.0f} samples/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="resume from latest checkpoint in --run-dir, or from the given path")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--data-check", type=int, default=0, metavar="ITERS")
    ap.add_argument("--limit-images", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    if args.data_check:
        data_check(cfg, args.run_dir, args.data_check, args.resume, args.limit_images)
        return
    raise SystemExit("GAN training is implemented in a later phase; use --data-check for Phase 1.")


if __name__ == "__main__":
    main()
