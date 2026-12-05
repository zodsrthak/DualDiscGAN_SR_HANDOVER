"""Phase 5: check that a configuration uses exactly the approved settings.

The approved values are written out below (APPROVED), separately from configs/default.yaml, so that
editing the YAML file cannot change what counts as approved. Changing an approved value needs a code
change here, a deviation entry and the owner's approval.

    from pilot.config import validate_config
    validate_config(cfg)                    # base config: raises PilotConfigError listing every problem
    validate_run_config(cfg, run)           # the config of one pilot / smoke run (see below)

Values that do not affect results (paths, number of loader workers) are not checked.
"""

INIT_SHA256 = "f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc"

# dotted key -> approved value
APPROVED = {
    # experiment
    "seed": 0,
    "scale": 4,
    # data
    "data.hr_crop": 128,
    "data.lr_crop": 32,
    "data.augment": True,
    "data.effective_batch": 16,
    "data.microbatch": 16,
    "data.use_npy_cache": True,
    "data.pilot_num_images": 200,
    # generator (RRDBNet, frozen init)
    "generator.in_nc": 3,
    "generator.out_nc": 3,
    "generator.nf": 64,
    "generator.nb": 23,
    "generator.gc": 32,
    "generator.res_scale": 0.2,
    "generator.lrelu_slope": 0.2,
    "generator.init_sha256": INIT_SHA256,
    "generator.init_input_order": "RGB",
    # discriminators
    "disc_spatial.channels": [64, 128, 256, 512],
    "disc_spatial.kernel": 4,
    "disc_spatial.stride": 2,
    "disc_spatial.logit_kernel": 3,
    "disc_spatial.spectral_norm": True,
    "disc_spatial.lrelu_slope": 0.2,
    "disc_spectral.channels": [64, 128, 256, 256, 512],
    "disc_spectral.kernel": 3,
    "disc_spectral.stride": 2,
    "disc_spectral.spectral_norm": True,
    "disc_spectral.lrelu_slope": 0.2,
    # spectral map
    "spectral_map.eps_mag": 1.0e-12,
    "spectral_map.sigma_floor": 1.0e-6,
    "spectral_map.stats_num_crops": 2000,
    "spectral_map.stats_seed": 12345,
    # losses
    "loss.w_l1": 0.01,
    "loss.w_vgg": 1.0,
    "loss.vgg_layer": "conv5_4",
    "loss.lambda_s": 0.005,
    "loss.spectral_ramp_iters": 2000,
    "loss.gan_type": "hinge",
    # optimisation
    "optim.betas": [0.9, 0.999],
    "optim.lr_g": 1.0e-4,
    "optim.lr_ds": 1.0e-4,
    "optim.lr_df": 5.0e-5,
    "optim.grad_clip_g": 10.0,
    "optim.amp": True,
    "optim.amp_cpu": False,
    "optim.ema": False,
    # training schedule and bookkeeping
    "train.lr_milestones_frac": [0.5, 0.75],
    "train.lr_gamma": 0.5,
    "train.ckpt_every": 1000,
    "train.val_every": 2000,
    "train.val_limit": None,
    "train.log_every": 100,
    # evaluation protocol
    "eval.shave": 4,
    "eval.lpips_net": "alex",
    "eval.fp32": True,
    "rse.num_bins": 64,
    "rse.r_max": 0.5,
    "rse.hf_start_bin": 16,
    "rse.log_eps": 1.0e-10,
    # pilot design (owner decisions, D22)
    "pilot.num_images": 200,
    "pilot.stage1_iters": 2000,
    "pilot.stage2_iters": 4000,
    "pilot.lambda_f_grid": [0.002, 0.005, 0.02],
    "pilot.lambda_fft_grid": [0.01, 0.1, 1.0],
    "pilot.widen.lambda_f.below": [0.001, 0.0005],
    "pilot.widen.lambda_f.above": [0.05, 0.1],
    "pilot.widen.lambda_fft.below": [0.001, 0.0001],
    "pilot.widen.lambda_fft.above": [10.0, 100.0],
    "pilot.max_extra_runs_per_arm": 2,
    "pilot.lpips_margin": 0.005,
    "pilot.collapse.window_iters": 1000,
    "pilot.collapse.max_df_loss": 0.05,
    "pilot.collapse.min_logit_gap": 4.0,
    "pilot.recovery_lr_df": 2.5e-5,
    "pilot.smoke.stage1_iters": 10,
    "pilot.smoke.stage2_iters": 10,
    "pilot.smoke.arm": "dual",
    "pilot.smoke.val_limit": 5,
    "budget.final_t4_gpu_hours": 20,
}

# Sections whose keys must be exactly the approved ones (no extra, possibly misspelt, keys).
CLOSED_SECTIONS = ("pilot", "budget")

# Keys a SMOKE run may set differently (bookkeeping only; never a model, loss or data setting).
SMOKE_MAY_CHANGE = ("train.val_every", "train.val_limit", "train.ckpt_every", "train.log_every")

ARM_LAMBDA_KEY = {"dual": "lambda_f", "spectral_loss": "lambda_fft"}


class PilotConfigError(ValueError):
    pass


def get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def same(a, b) -> bool:
    """Exact comparison that does not mix up True with 1 or 1 with 1.0-like strings."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _flat_keys(node, prefix):
    if isinstance(node, dict):
        out = []
        for k, v in node.items():
            out += _flat_keys(v, f"{prefix}.{k}")
        return out
    return [prefix]


def problems(cfg, allowed_to_differ=()):
    """List of human-readable problems (empty list = config is approved)."""
    out = []
    for key, want in APPROVED.items():
        if key in allowed_to_differ:
            continue
        try:
            got = get(cfg, key)
        except KeyError:
            out.append(f"{key}: missing (approved {want!r})")
            continue
        if not same(got, want):
            out.append(f"{key}: {got!r} != approved {want!r}")
    for section in CLOSED_SECTIONS:
        if section in cfg:
            extra = [k for k in _flat_keys(cfg[section], section) if k not in APPROVED]
            out += [f"{k}: not an approved key" for k in extra]
    return out


def validate_config(cfg):
    """Base config (configs/default.yaml, before any per-run override)."""
    p = problems(cfg)
    if p:
        raise PilotConfigError("config differs from the approved Phase 5 settings:\n  " + "\n  ".join(p))


def allowed_lambdas(arm):
    """Grid values plus the predefined widening values for one spectral arm (from APPROVED, not the YAML)."""
    key = ARM_LAMBDA_KEY[arm]
    return APPROVED[f"pilot.{key}_grid"] + APPROVED[f"pilot.widen.{key}.below"] + APPROVED[f"pilot.widen.{key}.above"]


def validate_run_config(cfg, mode, arm, recovery=False):
    """The full config of ONE run (base config + its --set overrides).

    mode     : "pilot" or "smoke"
    arm      : "baseline" (also Stage 1), "dual" or "spectral_loss"
    recovery : True only for a D_f-collapse recovery rerun (dual): lr_df = recovery_lr_df.
    The arm's own lambda must be a grid or widening value; the other arm's lambda keeps its default
    and is never used by this arm.
    """
    if mode not in ("pilot", "smoke"):
        raise PilotConfigError(f"unknown mode {mode!r}")
    if recovery and arm != "dual":
        raise PilotConfigError("a recovery rerun exists only for the dual arm")
    skip = set(SMOKE_MAY_CHANGE) if mode == "smoke" else set()
    skip |= {"loss.lambda_f", "loss.lambda_fft"}  # checked below
    if recovery:
        skip.add("optim.lr_df")
    p = problems(cfg, allowed_to_differ=skip)
    if mode == "smoke":
        t = cfg["train"]
        for k in ("val_every", "ckpt_every", "log_every"):
            if not (isinstance(t[k], int) and not isinstance(t[k], bool) and t[k] > 0):
                p.append(f"train.{k}: {t[k]!r} must be a positive integer")
        if not same(t["val_limit"], APPROVED["pilot.smoke.val_limit"]):
            p.append(f"train.val_limit: {t['val_limit']!r} != smoke value {APPROVED['pilot.smoke.val_limit']}")
    if recovery and not same(cfg["optim"]["lr_df"], APPROVED["pilot.recovery_lr_df"]):
        p.append(f"optim.lr_df: {cfg['optim']['lr_df']!r} != recovery value {APPROVED['pilot.recovery_lr_df']}")
    for a, key in ARM_LAMBDA_KEY.items():
        val = cfg["loss"][key]
        if a == arm:
            if not any(same(val, x) for x in allowed_lambdas(a)):
                p.append(f"loss.{key}: {val!r} is not an approved grid or widening value")
        elif not any(same(val, x) for x in APPROVED[f"pilot.{key}_grid"]):
            p.append(f"loss.{key}: {val!r} (unused by this arm) must keep a grid value")
    if p:
        raise PilotConfigError(f"{mode} run config for arm {arm!r} is not approved:\n  " + "\n  ".join(p))
