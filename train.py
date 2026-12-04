"""Training entry point.

Stage 1 (shared, G + D_s, constant LR, from the frozen init):
    python train.py --stage 1 --run-dir runs/stage1
Stage 2 (one arm, from the Stage-1 snapshot, LR x0.5 at 50% and 75%):
    python train.py --stage 2 --arm dual --snapshot runs/stage1/final.pt --run-dir runs/s2_dual
Resume after a disconnect (same command plus --resume):
    python train.py --stage 2 --arm dual --snapshot runs/stage1/final.pt --run-dir runs/s2_dual --resume
Data-pipeline check (Phase 1):
    python train.py --run-dir runs/datacheck --data-check 50 [--resume]

Safety checks (Phase 5, D22):
- Every checkpoint stores a run identity (stage, arm, iteration count, number of training images,
  config hash, snapshot hash). --resume refuses if any of these differ from the current command.
- A fresh (non --resume) run refuses a --run-dir that already holds results.
- Stage 2 refuses a snapshot that is not a finished Stage-1 run with the same training images and the
  same data / model settings.
- If a run stopped during a validation, --resume redoes that validation before continuing.

Data order: the loader index is the GLOBAL iteration (Stage-1 iterations + Stage-2 iteration), so
every arm sees exactly the same batches, and a resume continues the identical stream.
Outputs in --run-dir: config.yaml, run_info.jsonl, train_log.jsonl, val_log.jsonl,
checkpoints/iter_XXXXXXX.pt (atomic, every train.ckpt_every), final.pt + final.json (SHA-256).
"""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from data import build_train_dataset, eval_dataset, make_train_loader
from utils.checkpoint import (atomic_save, load_checkpoint, resolve_resume, save_training_state,
                              sha256_file)
from utils.runinfo import load_config, write_run_info
from utils.seed import seed_everything


# ----------------------------------------------------------------------------- data check (Phase 1)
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
            f.write("".join(line + "\n" for line in log_lines))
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


# ----------------------------------------------------------------------------- validation
class _ModuleUpscaler:
    """LR uint8 -> SR uint8 with the live generator, fp32, no autocast (locked protocol)."""

    def __init__(self, G, device):
        self.G, self.device = G, device

    @torch.no_grad()
    def __call__(self, lr_u8):
        from metrics import tensor_to_uint8
        x = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        return tensor_to_uint8(self.G(x))


def validate(trainer, cfg, lpips_fn, limit):
    from evaluate import evaluate
    t0 = time.time()
    trainer.G.eval()
    try:
        _, summary = evaluate(_ModuleUpscaler(trainer.G, trainer.device), eval_dataset(cfg, "div2k_valid"),
                              None, limit, lpips_fn, log=lambda *_: None)
    finally:
        trainer.G.train()
    out = {k: v["mean"] for k, v in summary.items() if isinstance(v, dict)}
    out.update(num_images=summary["num_images"], val_seconds=time.time() - t0)
    if trainer.device == "cuda":
        out["peak_vram_GB_so_far"] = torch.cuda.max_memory_allocated() / 1e9
    return out


# ----------------------------------------------------------------------------- run identity
# Settings that do not change results; they may differ between a run and its resume.
OPERATIONAL_KEYS = {"paths": None, "data": ["num_workers"]}
# Settings a Stage-2 run must share with its Stage-1 snapshot (data order and model shapes).
SNAPSHOT_SHARED = ["seed", "scale", "data", "generator", "disc_spatial"]


def config_hash(cfg) -> str:
    c = json.loads(json.dumps(cfg))
    c.pop("paths", None)
    for k in OPERATIONAL_KEYS["data"]:
        c.get("data", {}).pop(k, None)
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def shared_settings(cfg) -> dict:
    out = {k: json.loads(json.dumps(cfg.get(k))) for k in SNAPSHOT_SHARED}
    for k in OPERATIONAL_KEYS["data"]:
        out["data"].pop(k, None)
    return out


def run_identity(cfg, stage, arm, total, limit_images, snapshot_sha=None) -> dict:
    return {"stage": stage, "arm": arm, "total_iters": total, "limit_images": limit_images,
            "config_sha256": config_hash(cfg), "snapshot_sha256": snapshot_sha}


def check_snapshot(snap, cfg, limit_images):
    """A Stage-2 start must come from a FINISHED Stage-1 run on the same images and settings."""
    ident = snap.get("run_identity")
    if snap["trainer"]["stage"] != 1 or not ident or ident["stage"] != 1:
        raise RuntimeError("--snapshot must be the final.pt of a Stage-1 run (with a run identity)")
    if snap["stage_iter"] != ident["total_iters"]:
        raise RuntimeError(f"snapshot is not finished: {snap['stage_iter']} of {ident['total_iters']} iterations")
    if ident["limit_images"] != limit_images:
        raise RuntimeError(f"snapshot used --limit-images {ident['limit_images']}, this run {limit_images}")
    a, b = shared_settings(snap["trainer"]["config"]), shared_settings(cfg)
    if a != b:
        diff = [k for k in SNAPSHOT_SHARED if a[k] != b[k]]
        raise RuntimeError(f"snapshot settings differ from this run in: {diff}")


def run_dir_has_results(run_dir) -> bool:
    return any(os.path.exists(os.path.join(run_dir, n))
               for n in ("checkpoints", "final.pt", "train_log.jsonl", "val_log.jsonl"))


# ----------------------------------------------------------------------------- training
def train(args, cfg):
    from models import load_verified_init
    from trainer import Trainer

    arm = "baseline" if args.stage == 1 else args.arm
    t_cfg = cfg["train"]
    total = args.iters or (t_cfg["stage1_iters"] if args.stage == 1 else t_cfg["stage2_iters"])
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    trainer = Trainer(cfg, arm, args.stage)
    dev = trainer.device
    extra = {"stage": args.stage, "arm": arm, "total_iters": total, "limit_images": args.limit_images}

    snapshot_sha = None
    if args.stage == 2:
        if not args.snapshot:
            raise SystemExit("Stage 2 needs --snapshot (the Stage-1 final.pt)")
        snapshot_sha = sha256_file(args.snapshot)
    identity = run_identity(cfg, args.stage, arm, total, args.limit_images, snapshot_sha)
    extra["run_identity"] = identity

    ck = resolve_resume(run_dir, args.resume)
    if not ck and run_dir_has_results(run_dir):
        raise SystemExit(f"{run_dir} already holds results: use --resume, or choose a new --run-dir")
    pending_val = False
    if ck:
        state = load_checkpoint(ck, map_location=dev)
        old = state.get("run_identity")
        if old != identity:
            diff = {k: (None if old is None else old.get(k), identity[k]) for k in identity
                    if old is None or old.get(k) != identity[k]}
            raise SystemExit(f"refusing to resume {ck}: run identity changed {diff}")
        trainer.load_state_dict(state["trainer"], strict_arm=True)
        start, offset = state["stage_iter"], state["global_offset"]
        extra.update(resumed_from=ck, resumed_sha256=sha256_file(ck))
        for name in ("train_log.jsonl", "val_log.jsonl"):  # drop entries written after the checkpoint
            p = os.path.join(run_dir, name)
            if os.path.exists(p):
                keep = [ln for ln in open(p) if ln.strip() and json.loads(ln)["stage_iter"] <= start]
                with open(p, "w") as f:
                    f.writelines(keep)
        # a validation due at this checkpoint that never finished is redone first
        if t_cfg["val_every"] and start > 0 and (start % t_cfg["val_every"] == 0 or start == total):
            vp = os.path.join(run_dir, "val_log.jsonl")
            done_vals = [json.loads(ln)["stage_iter"] for ln in open(vp) if ln.strip()] if os.path.exists(vp) else []
            pending_val = start not in done_vals
        print(f"resumed {ck} at stage iteration {start}" + (" (redoing its validation)" if pending_val else ""))
    elif args.stage == 1:
        init = cfg["generator"]["init_checkpoint"]
        sha = sha256_file(init)
        if cfg["generator"].get("init_sha256") and sha != cfg["generator"]["init_sha256"]:
            raise RuntimeError(f"init checkpoint hash {sha} != pinned {cfg['generator']['init_sha256']}")
        load_verified_init(trainer.G, init)
        trainer.G.to(dev)
        start, offset = 0, 0
        extra.update(init_checkpoint=init, init_sha256=sha)
    else:
        snap = load_checkpoint(args.snapshot, map_location=dev)
        check_snapshot(snap, cfg, args.limit_images)
        trainer.load_state_dict(snap["trainer"], strict_arm=False)
        start, offset = 0, snap["stage_iter"]  # data continues after the Stage-1 samples
        extra.update(snapshot=args.snapshot, snapshot_sha256=snapshot_sha)
    write_run_info(run_dir, cfg, extra)

    lpips_fn = None
    if t_cfg["val_every"]:
        from metrics import LPIPSMetric
        lpips_fn = LPIPSMetric(cfg["eval"]["lpips_net"], dev)
    ds = build_train_dataset(cfg, args.limit_images)
    loader = make_train_loader(cfg, offset + start, total - start, dataset=ds)
    log_path, val_path = os.path.join(run_dir, "train_log.jsonl"), os.path.join(run_dir, "val_log.jsonl")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if pending_val:
        v = validate(trainer, cfg, lpips_fn, t_cfg.get("val_limit"))
        v.update(stage_iter=start, global_iter=offset + start, redone_after_resume=True)
        with open(val_path, "a") as f:
            f.write(json.dumps(v) + "\n")

    agg, n_agg, t0 = {}, 0, time.time()
    for i, batch in enumerate(loader, start=start):
        lr_factor = trainer.set_lr(i, total)
        log = trainer.train_step(batch["lr"], batch["hr"], stage2_iter=i if args.stage == 2 else 0)
        if log.pop("nonfinite"):
            atomic_save({"stage_iter": i, "trainer": trainer.state_dict(), "log": log},
                        os.path.join(run_dir, "nonfinite_dump.pt"))
            raise FloatingPointError(f"non-finite loss at stage iteration {i}: {log}")
        for k, v in log.items():
            if math.isfinite(v):
                agg[k] = agg.get(k, 0.0) + v
        agg["g/step_skipped_count"] = agg.get("g/step_skipped_count", 0.0) + log["g/step_skipped"]
        n_agg += 1
        done = i + 1
        if done % t_cfg["log_every"] == 0 or done == total:
            dt = time.time() - t0
            rec = {k: v / n_agg for k, v in agg.items() if k != "g/step_skipped_count"}
            rec.update(stage_iter=done, global_iter=offset + done, lr_factor=lr_factor,
                       it_per_s=n_agg / dt, skipped_g_steps=agg.get("g/step_skipped_count", 0.0))
            if dev == "cuda":
                rec["peak_vram_GB"] = torch.cuda.max_memory_allocated() / 1e9
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{arm} s{args.stage}] it {done}/{total} " + " ".join(
                f"{k}={rec[k]:.4g}" for k in ("g/total", "g/vgg_raw", "g/adv_s_raw", "d_s/loss", "d_f/loss",
                                             "g/spec_raw", "it_per_s") if k in rec))
            agg, n_agg, t0 = {}, 0, time.time()
        if done % t_cfg["ckpt_every"] == 0 or done == total:
            save_training_state(run_dir, done, {"stage_iter": done, "global_offset": offset,
                                                "run_identity": identity, "trainer": trainer.state_dict()})
        if t_cfg["val_every"] and (done % t_cfg["val_every"] == 0 or done == total):
            v = validate(trainer, cfg, lpips_fn, t_cfg.get("val_limit"))
            v.update(stage_iter=done, global_iter=offset + done)
            with open(val_path, "a") as f:
                f.write(json.dumps(v) + "\n")
            print(f"[val] it {done}: " + " ".join(f"{k}={v[k]:.4f}" for k in ("psnr_y", "lpips", "rse_hf")))

    final = atomic_save({"stage_iter": total, "global_offset": offset, "run_identity": identity,
                         "trainer": trainer.state_dict()}, os.path.join(run_dir, "final.pt"))
    rec = {"final": final, "sha256": sha256_file(final), "stage": args.stage, "arm": arm,
           "stage_iters": total, "global_iters_end": offset + total, "run_identity": identity}
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print("final checkpoint:", rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--arm", choices=["baseline", "spectral_loss", "dual"], default="baseline")
    ap.add_argument("--snapshot", help="Stage-1 final.pt (Stage 2 only)")
    ap.add_argument("--iters", type=int, help="override train.stage{1,2}_iters (pilot)")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="resume from latest checkpoint in --run-dir, or from the given path")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--data-check", type=int, default=0, metavar="ITERS")
    ap.add_argument("--limit-images", type=int, default=None, help="first N DIV2K train images (pilot)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    if args.data_check:
        data_check(cfg, args.run_dir, args.data_check, args.resume, args.limit_images)
        return
    if args.stage is None:
        raise SystemExit("--stage is required for training")
    if args.stage == 1 and args.arm != "baseline":
        raise SystemExit("Stage 1 is shared (G + D_s): do not pass --arm")
    train(args, cfg)


if __name__ == "__main__":
    main()
