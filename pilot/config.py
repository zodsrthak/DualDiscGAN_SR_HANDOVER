"""Phase 5: check that a configuration uses exactly the approved settings.

The approved values are written out below (APPROVED), separately from configs/default.yaml, so that
editing the YAML file cannot change what counts as approved. Changing an approved value needs a code
change here, a deviation entry and the owner's approval.

    from pilot.config import validate_config
    validate_config(cfg)                    # base config: raises PilotConfigError listing every problem
    validate_run_config(cfg, mode, arm)     # the config of one pilot / smoke run (see below)
    validate_run_request(cfg, mode=..., stage=..., arm=..., total_iters=..., limit_images=...,
                         stage1_iters=..., recovery=...)   # everything train.py is asked to run

train.py calls validate_run_request() before it creates or changes anything (run folder, cache,
checkpoint, optimizer, record); a refused run leaves no trace.

Every key of the config must be known: an APPROVED key, or one of OTHER_KEYS (operational keys
whose values do not affect results, the two pilot-tuned lambdas, and the main-run lengths, which a
pilot / smoke run does not use and must leave unchanged). Values that do not affect results (paths,
number of loader workers) are only type-checked.

Widening values (P6) and D_f-collapse recovery reruns (P7) are only accepted when the caller passes
an authorization produced by the frozen selection procedure (widening=..., recovery_authorized=True).
train.py has no such authorization source yet (the selection procedure over verified run evidence is
a later stage), so it passes none: today every widening value and every recovery rerun is refused.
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
# (Since Stage 4 every section is closed: see OTHER_KEYS.)
CLOSED_SECTIONS = ("pilot", "budget")

# Keys a config may hold besides APPROVED. Their values are checked as noted, not against APPROVED.
OPERATIONAL_KEYS = {   # do not affect results; type-checked only (file CONTENTS are in the run identity)
    **{f"paths.{k}": str for k in ("data_root", "cache_root", "runs_root", "div2k_train_hr", "div2k_train_lr",
                                   "div2k_valid_hr", "div2k_valid_lr", "bsd100_hr", "bsd100_lr",
                                   "urban100_hr", "urban100_lr")},
    "generator.init_checkpoint": str,
    "generator.external_esrgan": str,
    "spectral_map.stats_file": str,
    "data.num_workers": int,
}
TUNED_KEYS = ("loss.lambda_f", "loss.lambda_fft")   # checked per arm by validate_run_config
# Main-run settings a pilot / smoke run does not use (its length is passed as --iters and checked
# against pilot.* below). Pinned to the repository values so that a pilot or smoke config cannot
# carry an unnoticed change; these are NOT approvals of the main-run lengths.
UNUSED_IN_PILOT = {"train.stage1_iters": 30000, "train.stage2_iters": 20000, "train.fallback_l1_iters": 30000}
OTHER_KEYS = set(OPERATIONAL_KEYS) | set(TUNED_KEYS) | set(UNUSED_IN_PILOT)

MODES = ("smoke", "pilot")
ARMS = ("baseline", "spectral_loss", "dual")

# Keys a SMOKE run may set differently (bookkeeping only; never a model, loss or data setting).
SMOKE_MAY_CHANGE = ("train.val_every", "train.val_limit", "train.ckpt_every", "train.log_every")
# ...and the exact values it must set them to (integers). Source: the M8 smoke run list of the owner-
# authorized commit 588e9b7 (main, scripts/run_pilot.py plan_runs: val_every = the smoke stage length
# (10 in both stages), ckpt_every 5, log_every 5) and pilot.smoke.val_limit (5 DIV2K val images).
# The owner's M8 authorization (2026-12-04) named that commit and the 10 + 10 iterations, dual arm and
# 5 validation images; these keys are not in configs/default.yaml, so they are fixed here.
SMOKE_BOOKKEEPING = {"train.val_every": 10, "train.ckpt_every": 5, "train.log_every": 5}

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
    if not isinstance(cfg, dict):
        return [f"config is a {type(cfg).__name__}, not a mapping"]
    flat = [k for section, node in cfg.items() for k in _flat_keys(node, str(section))]
    out += [f"{k}: not an approved key" for k in flat if k not in APPROVED and k not in OTHER_KEYS]
    for key, typ in OPERATIONAL_KEYS.items():
        try:
            got = get(cfg, key)
        except KeyError:
            out.append(f"{key}: missing")
            continue
        if not isinstance(got, typ) or isinstance(got, bool) or (typ is int and got < 0) or (typ is str and not got):
            out.append(f"{key}: {got!r} is not a valid {'non-negative integer' if typ is int else 'path'}")
    for key in TUNED_KEYS:
        try:
            get(cfg, key)
        except KeyError:
            out.append(f"{key}: missing")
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


def validate_run_config(cfg, mode, arm, recovery=False, allowed=None):
    """The full config of ONE run (base config + its --set overrides).

    mode     : "pilot" or "smoke"
    arm      : "baseline" (also Stage 1), "dual" or "spectral_loss"
    recovery : True only for a D_f-collapse recovery rerun (dual): lr_df = recovery_lr_df.
    allowed  : the lambda values this run may use for its arm (default: grid + every widening value;
               validate_run_request passes only the grid plus authorized widening values).
    The arm's own lambda must be one of `allowed`; the other arm's lambda must keep a grid value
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
    if arm not in ARMS:
        raise PilotConfigError(f"unknown arm {arm!r}")
    p = problems(cfg, allowed_to_differ=skip)
    if not isinstance(cfg, dict):
        raise PilotConfigError("; ".join(p))
    missing = object()

    def val_of(dotted):
        try:
            return get(cfg, dotted)
        except KeyError:
            p.append(f"{dotted}: missing")
            return missing
    if mode == "smoke":
        for key, want in SMOKE_BOOKKEEPING.items():
            v = val_of(key)
            if v is not missing and not (isinstance(v, int) and not isinstance(v, bool) and v == want):
                p.append(f"{key}: {v!r} != smoke value {want} (an integer)")
        v = val_of("train.val_limit")
        if v is not missing and not same(v, APPROVED["pilot.smoke.val_limit"]):
            p.append(f"train.val_limit: {v!r} != smoke value {APPROVED['pilot.smoke.val_limit']}")
    if recovery:
        v = val_of("optim.lr_df")
        if v is not missing and not same(v, APPROVED["pilot.recovery_lr_df"]):
            p.append(f"optim.lr_df: {v!r} != recovery value {APPROVED['pilot.recovery_lr_df']}")
    for a, key in ARM_LAMBDA_KEY.items():
        val = val_of(f"loss.{key}")
        if val is missing:
            continue
        if a == arm:
            ok = allowed_lambdas(a) if allowed is None else allowed
            if not any(same(val, x) for x in ok):
                grid = APPROVED[f"pilot.{key}_grid"]
                why = ("a widening value needs an authorization from the pilot selection procedure (P6)"
                       if any(same(val, x) for x in allowed_lambdas(a)) and not any(same(val, x) for x in grid)
                       else "not an approved grid or widening value")
                p.append(f"loss.{key}: {val!r} is not allowed for this run: {why}")
        elif not any(same(val, x) for x in APPROVED[f"pilot.{key}_grid"]):
            p.append(f"loss.{key}: {val!r} (unused by this arm) must keep a grid value")
    if p:
        raise PilotConfigError(f"{mode} run config for arm {arm!r} is not approved:\n  " + "\n  ".join(p))


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_run_request(cfg, *, mode, stage, arm, total_iters, limit_images, stage1_iters=None,
                         recovery=False, widening=(), recovery_authorized=False):
    """Everything one train.py run is asked to do, checked before anything is created.

    mode / stage / arm      smoke or pilot; Stage 1 is the shared baseline; a smoke Stage 2 uses
                            pilot.smoke.arm only
    total_iters             exactly pilot.stage{1,2}_iters (pilot) or pilot.smoke.stage{1,2}_iters (smoke)
    limit_images            exactly pilot.num_images (both modes; the smoke run uses the pilot data)
    stage1_iters            Stage 2: the Stage-1 length of the same mode; Stage 1: absent
    lambdas                 the arm's own lambda from the grid, or a widening value listed in
                            `widening` (an authorization of the selection procedure, P6); smoke runs
                            use grid values only
    recovery                pilot mode, Stage 2, dual only, and only with recovery_authorized=True (the
                            original run's D_f collapse established by the selection procedure, P7)
    config                  validate_run_config (every key known; every approved value unchanged
                            except the smoke bookkeeping keys, which must hold exactly
                            SMOKE_BOOKKEEPING and pilot.smoke.val_limit)
    Raises PilotConfigError listing every problem.
    """
    p = []
    if mode not in MODES:
        raise PilotConfigError(f"mode {mode!r} is not one of {MODES}")
    if not (_int(stage) and stage in (1, 2)):
        raise PilotConfigError(f"stage {stage!r} is not 1 or 2")
    if arm not in ARMS:
        raise PilotConfigError(f"arm {arm!r} is not one of {ARMS}")
    if stage == 1 and arm != "baseline":
        p.append(f"arm {arm!r}: Stage 1 is the shared G + D_s run (baseline)")
    if mode == "smoke" and stage == 2 and arm != APPROVED["pilot.smoke.arm"]:
        p.append(f"arm {arm!r}: a smoke Stage 2 uses arm {APPROVED['pilot.smoke.arm']!r} only")
    src = "pilot.smoke" if mode == "smoke" else "pilot"
    want_total = APPROVED[f"{src}.stage{stage}_iters"]
    if not (_int(total_iters) and total_iters == want_total):
        p.append(f"iterations {total_iters!r} != {src}.stage{stage}_iters = {want_total} (pass --iters {want_total})")
    if not (_int(limit_images) and limit_images == APPROVED["pilot.num_images"]):
        p.append(f"training images {limit_images!r} != pilot.num_images = {APPROVED['pilot.num_images']} "
                 f"(pass --limit-images {APPROVED['pilot.num_images']})")
    want_s1 = APPROVED[f"{src}.stage1_iters"]
    if stage == 2 and not (_int(stage1_iters) and stage1_iters == want_s1):
        p.append(f"Stage-1 snapshot iterations {stage1_iters!r} != {src}.stage1_iters = {want_s1} "
                 f"(pass --stage1-iters {want_s1})")
    if stage == 1 and stage1_iters is not None:
        p.append("--stage1-iters is a Stage-2 option")
    if not isinstance(recovery, bool):
        p.append(f"recovery {recovery!r} is not True / False")
    elif recovery:
        if mode != "pilot" or stage != 2 or arm != "dual":
            p.append("a recovery rerun exists only for a pilot Stage-2 dual run")
        elif not recovery_authorized:
            p.append("a recovery rerun needs the selection procedure's finding that the original run with this "
                     "lambda_f collapsed (P7); no such authorization was given, so it is refused")
    for key, val in UNUSED_IN_PILOT.items():
        try:
            got = get(cfg, key)
        except KeyError:
            continue                     # reported as missing below
        if not same(got, val):
            p.append(f"{key}: {got!r} != {val!r} (a main-run setting; a {mode} run must leave it unchanged)")
    allowed = None
    if arm in ARM_LAMBDA_KEY:
        key = ARM_LAMBDA_KEY[arm]
        widen = APPROVED[f"pilot.widen.{key}.below"] + APPROVED[f"pilot.widen.{key}.above"]
        bad = [w for w in widening if not any(same(w, x) for x in widen)]
        if bad:
            p.append(f"widening authorization {bad} is not a predefined widening value of {key}")
        if mode == "smoke" and widening:
            p.append("a smoke run never uses widening values")
        allowed = APPROVED[f"pilot.{key}_grid"] + ([] if mode == "smoke" else
                                                   [w for w in widening if any(same(w, x) for x in widen)])
    elif widening:
        p.append(f"arm {arm!r} has no tuned lambda; a widening authorization does not apply")
    try:
        validate_run_config(cfg, mode, arm, recovery=(recovery is True and arm == "dual" and mode == "pilot"),
                            allowed=allowed)
    except PilotConfigError as e:
        lines = str(e).splitlines()
        p += [ln.strip() for ln in lines[1:]] if len(lines) > 1 else lines
    if p:
        raise PilotConfigError(f"{mode} Stage-{stage} {arm} run refused before anything was created:\n  "
                               + "\n  ".join(p))
