"""Training entry point.

Stage 1 (shared, G + D_s, constant LR, from the frozen init):
    python train.py --stage 1 --run-dir runs/stage1
Stage 2 (one arm, from the Stage-1 snapshot, LR x0.5 at 50% and 75%):
    python train.py --stage 2 --arm dual --snapshot runs/stage1/final.pt --run-dir runs/s2_dual
Resume after a disconnect (same command plus --resume):
    python train.py --stage 2 --arm dual --snapshot runs/stage1/final.pt --run-dir runs/s2_dual --resume
Data-pipeline check (Phase 1):
    python train.py --run-dir runs/datacheck --data-check 50 [--resume]

Run protection (Phase 5, D22; pilot/identity.py):
- Every checkpoint stores the full run identity: content SHA-256 of all training / validation images,
  npy cache files, manifest rows, init checkpoint, spectral statistics, VGG / LPIPS weights, the
  result-relevant config and source code, and the Stage-1 snapshot. --resume refuses ANY difference.
- A fresh run refuses a --run-dir that holds any file; --resume without a checkpoint refuses too
  (an interrupted run is never overwritten). Resuming a finished run changes nothing.
- A validation that was due at the resume checkpoint and is missing or incomplete is run again.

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
from pilot.identity import build_identity, compare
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
    trainer.G.eval()
    try:
        _, summary = evaluate(_ModuleUpscaler(trainer.G, trainer.device), eval_dataset(cfg, "div2k_valid"),
                              None, limit, lpips_fn, log=lambda *_: None)
    finally:
        trainer.G.train()
    return {k: v["mean"] for k, v in summary.items() if isinstance(v, dict)} | {"num_images": summary["num_images"]}


# ----------------------------------------------------------------------------- run protection
def read_jsonl(path):
    """Entries of a JSON-lines log. A half-written LAST line (crash during a write) is dropped;
    a damaged line anywhere else is an error."""
    if not os.path.exists(path):
        return []
    lines = [ln for ln in open(path).read().split("\n") if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"dropping a half-written last line of {path}")
                break
            raise RuntimeError(f"{path}: damaged line {i + 1}")
    return out


def write_jsonl(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def expected_val_images(cfg):
    n = len(eval_dataset(cfg, "div2k_valid"))
    lim = cfg["train"].get("val_limit")
    return min(n, lim) if lim else n


def training_inputs(cfg, limit_images):
    """The training dataset, the exact files it reads (pairs and npy cache) and the validation pairs."""
    ds = build_train_dataset(cfg, limit_images)
    cache_files = None
    if ds.store.cache_dir:
        ds.store.ensure_all()  # build missing cache files now, so their contents can be hashed
        cache_files = {n: [os.path.join(ds.store.cache_dir, f"{n}_{k}.npy") for k in ("hr", "lr")]
                       for n, _, _ in ds.pairs}
    val_pairs = eval_dataset(cfg, "div2k_valid").pairs if cfg["train"]["val_every"] else []
    return ds, cache_files, val_pairs


# ----------------------------------------------------------------------------- training
def train(args, cfg):
    from models import load_verified_init
    from trainer import Trainer

    arm = "baseline" if args.stage == 1 else args.arm
    t_cfg = cfg["train"]
    total = args.iters or (t_cfg["stage1_iters"] if args.stage == 1 else t_cfg["stage2_iters"])
    run_dir = args.run_dir
    if args.stage == 2 and not args.snapshot:
        raise SystemExit("Stage 2 needs --snapshot (the Stage-1 final.pt)")

    # never overwrite: a finished run stays as it is; an unfinished one is only resumed
    final_json = os.path.join(run_dir, "final.json")
    if args.resume and os.path.exists(final_json):
        rec = json.load(open(final_json))
        if sha256_file(os.path.join(run_dir, "final.pt")) != rec["sha256"]:
            raise SystemExit(f"{run_dir}/final.pt does not match final.json: inspect it, nothing was changed")
        print(f"{run_dir} is already finished (final.pt hash verified); nothing to do")
        return
    ck = resolve_resume(run_dir, args.resume)
    if not ck:
        if args.resume:
            raise SystemExit(f"--resume: no checkpoint in {run_dir}. The folder is kept as it is; "
                             "start the run again in a NEW --run-dir.")
        if os.path.isdir(run_dir) and os.listdir(run_dir):
            raise SystemExit(f"{run_dir} already holds files: use --resume, or choose a new --run-dir")
    os.makedirs(run_dir, exist_ok=True)
    trainer = Trainer(cfg, arm, args.stage)
    dev = trainer.device
    extra = {"stage": args.stage, "arm": arm, "total_iters": total, "limit_images": args.limit_images}

    lpips_fn = None
    if t_cfg["val_every"]:
        from metrics import LPIPSMetric
        lpips_fn = LPIPSMetric(cfg["eval"]["lpips_net"], dev)
    ds, cache_files, val_pairs = training_inputs(cfg, args.limit_images)
    identity = build_identity(cfg, args.stage, arm, total, args.limit_images, ds.pairs, val_pairs, cache_files,
                              snapshot_path=args.snapshot if args.stage == 2 else None,
                              with_validation=bool(t_cfg["val_every"]))
    extra["run_identity_sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    pending_val = False
    log_path, val_path = os.path.join(run_dir, "train_log.jsonl"), os.path.join(run_dir, "val_log.jsonl")
    if ck:
        state = load_checkpoint(ck, map_location=dev)
        diffs = compare(state.get("run_identity") or {}, identity)
        if diffs:
            raise SystemExit(f"refusing to resume {ck}: the run identity differs in {len(diffs)} place(s): "
                             + ", ".join(diffs[:20]))
        trainer.load_state_dict(state["trainer"], strict_arm=True)
        start, offset = state["stage_iter"], state["global_offset"]
        extra.update(resumed_from=ck, resumed_sha256=sha256_file(ck))
        for p in (log_path, val_path):  # drop entries written after the checkpoint
            if os.path.exists(p):
                write_jsonl(p, [e for e in read_jsonl(p) if e["stage_iter"] <= start])
        # a validation due at this checkpoint must exist AND be complete; otherwise it is run again
        if t_cfg["val_every"] and start > 0 and (start % t_cfg["val_every"] == 0 or start == total):
            done = [e for e in read_jsonl(val_path) if e["stage_iter"] == start and e.get("complete")]
            if not done:
                pending_val = True
                write_jsonl(val_path, [e for e in read_jsonl(val_path) if e["stage_iter"] != start])
        print(f"resumed {ck} at stage iteration {start}" + (" (its validation is run again)" if pending_val else ""))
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
        if snap["trainer"]["stage"] != 1:
            raise RuntimeError("--snapshot must be a Stage-1 final checkpoint")
        trainer.load_state_dict(snap["trainer"], strict_arm=False)
        start, offset = 0, snap["stage_iter"]  # data continues after the Stage-1 samples
        extra.update(snapshot=args.snapshot, snapshot_sha256=sha256_file(args.snapshot))
    write_run_info(run_dir, cfg, extra)
    n_val_expected = expected_val_images(cfg) if t_cfg["val_every"] else 0

    def run_validation(stage_iter, **flags):
        v = validate(trainer, cfg, lpips_fn, t_cfg.get("val_limit"))
        v.update(stage_iter=stage_iter, global_iter=offset + stage_iter, expected_images=n_val_expected,
                 complete=v["num_images"] == n_val_expected, **flags)
        with open(val_path, "a") as f:
            f.write(json.dumps(v) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if not v["complete"]:
            raise RuntimeError(f"validation at {stage_iter} used {v['num_images']} of {n_val_expected} images")
        return v

    loader = make_train_loader(cfg, offset + start, total - start, dataset=ds)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if pending_val:
        run_validation(start, redone_after_resume=True)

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
            v = run_validation(done)
            print(f"[val] it {done}: " + " ".join(f"{k}={v[k]:.4f}" for k in ("psnr_y", "lpips", "rse_hf")))

    final = atomic_save({"stage_iter": total, "global_offset": offset, "run_identity": identity,
                         "trainer": trainer.state_dict()}, os.path.join(run_dir, "final.pt"))
    rec = {"final": final, "sha256": sha256_file(final), "stage": args.stage, "arm": arm,
           "stage_iters": total, "global_iters_end": offset + total,
           "run_identity_sha256": extra["run_identity_sha256"]}
    write_json_atomic(final_json, rec)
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
