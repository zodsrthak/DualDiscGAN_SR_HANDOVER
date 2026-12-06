"""Pinned, restricted loading of the third-party pretrained weights (Phase 5 hardening).

Three files are used besides the project's own init checkpoint:

    VGG-19 IMAGENET1K_V1   (VGG loss)          torch hub cache, from download.pytorch.org
    AlexNet IMAGENET1K_V1  (LPIPS backbone)    torch hub cache, from download.pytorch.org
    LPIPS v0.1 alex.pth    (LPIPS linear part) installed lpips package resource

Each is pinned by its full SHA-256 (and size). The file is read ONCE into memory, those bytes are
hashed, and only matching bytes are deserialised, with torch.load(weights_only=True) (tensors and
plain containers only; a file can never run code). There is no unrestricted fallback. Every key,
shape and dtype is checked explicitly against the expected layout before any value is copied.

A missing hub file is downloaded to a temporary file in the cache folder, verified, and only then
moved into place: a failed or wrong download never enters the cache. A cached file with the wrong
hash is refused and left as it is (delete it to download it again).

The models are built exactly as torchvision / lpips build them (same constructors, so the same
random-number draws), then the verified weights are copied in: parameters, outputs and the global
RNG state afterwards are identical to torchvision's / lpips' own loading (tests/test_p5_pretrained.py).

Provenance (docs/phase5_run_protection.md, section 5): the VGG-19 and AlexNet digests were
CALCULATED from fresh downloads from the official URLs (no full checksum is published; only the
8-hex prefix in the file name, which matches). The LPIPS alex.pth digest is VERIFIED against PyPI's
published wheel digest and the wheel's RECORD entry.
"""
import hashlib
import importlib.metadata
import io
import os
import tempfile

import torch

VGG19 = {"url": "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth",
         "sha256": "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44", "size": 574673361}
ALEXNET = {"url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
           "sha256": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02", "size": 244408911}
LPIPS_VERSION = "0.1.4"
LPIPS_ALEX_LINEAR = {"resource": ("weights", "v0.1", "alex.pth"),
                     "sha256": "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0", "size": 6009}

# torchvision AlexNet state-dict layout (the file); LPIPS uses the "features." part
ALEXNET_LAYOUT = {
    "features.0.weight": (64, 3, 11, 11), "features.0.bias": (64,),
    "features.3.weight": (192, 64, 5, 5), "features.3.bias": (192,),
    "features.6.weight": (384, 192, 3, 3), "features.6.bias": (384,),
    "features.8.weight": (256, 384, 3, 3), "features.8.bias": (256,),
    "features.10.weight": (256, 256, 3, 3), "features.10.bias": (256,),
    "classifier.1.weight": (4096, 9216), "classifier.1.bias": (4096,),
    "classifier.4.weight": (4096, 4096), "classifier.4.bias": (4096,),
    "classifier.6.weight": (1000, 4096), "classifier.6.bias": (1000,),
}
LPIPS_LINEAR_LAYOUT = {f"lin{i}.model.1.weight": (1, c, 1, 1) for i, c in enumerate((64, 192, 384, 256, 256))}


class PretrainedWeightsError(RuntimeError):
    """A pretrained-weight file that is missing, changed, not plain data, or of the wrong layout."""


def hub_path(spec):
    """The torch hub cache location torchvision itself uses for this file."""
    return os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(spec["url"]))


def lpips_linear_path():
    import lpips
    return os.path.join(os.path.dirname(lpips.__file__), *LPIPS_ALEX_LINEAR["resource"])


def _verified_bytes(path, spec, what):
    with open(path, "rb") as f:
        data = f.read()
    h = hashlib.sha256(data).hexdigest()
    if h != spec["sha256"] or len(data) != spec["size"]:
        raise PretrainedWeightsError(
            f"{what} {path}: SHA-256 {h} ({len(data)} bytes) != pinned {spec['sha256']} ({spec['size']} bytes); "
            "it was NOT loaded and was left as it is (delete it to download it again)")
    return data


def _restricted_state_dict(data, path):
    try:
        sd = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:
        raise PretrainedWeightsError(f"{path} cannot be loaded as plain weights (weights_only=True): "
                                     f"{type(e).__name__}") from e
    if not isinstance(sd, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in sd.items()):
        raise PretrainedWeightsError(f"{path} is not a plain state dict of tensors")
    return sd


def check_layout(sd, layout, what):
    """Exactly the expected keys, each a float32 tensor of the expected shape."""
    problems = []
    missing, extra = sorted(set(layout) - set(sd)), sorted(set(sd) - set(layout))
    if missing:
        problems.append(f"missing keys {missing}")
    if extra:
        problems.append(f"unexpected keys {extra}")
    for k in sorted(set(layout) & set(sd)):
        if tuple(sd[k].shape) != tuple(layout[k]):
            problems.append(f"{k}: shape {tuple(sd[k].shape)} != {tuple(layout[k])}")
        if sd[k].dtype != torch.float32:
            problems.append(f"{k}: dtype {sd[k].dtype} != torch.float32")
    if problems:
        raise PretrainedWeightsError(f"{what} has an unexpected layout: " + "; ".join(problems))


def _download(spec, dest):
    """Download to a temp file in the cache folder; it enters the cache only once verified."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".partial", dir=os.path.dirname(dest))
    os.close(fd)
    try:
        torch.hub.download_url_to_file(spec["url"], tmp, hash_prefix=None, progress=False)
        _verified_bytes(tmp, spec, "downloaded file")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_hub_weights(spec):
    """State dict of a pinned torch-hub file (downloaded and verified first if not cached)."""
    path = hub_path(spec)
    if not os.path.exists(path):
        _download(spec, path)
    return _restricted_state_dict(_verified_bytes(path, spec, "pretrained weights"), path)


def _copy_checked(targets, sd, what):
    """Copy sd[k] into targets[k] (parameters) after an explicit key / shape / dtype check."""
    layout = {k: tuple(t.shape) for k, t in targets.items()}
    check_layout(sd, layout, what)
    for k, t in targets.items():
        if t.dtype != sd[k].dtype:
            raise PretrainedWeightsError(f"{what}: {k} dtype {sd[k].dtype} != model {t.dtype}")
    with torch.no_grad():
        for k, t in targets.items():
            t.copy_(sd[k])


def vgg19_imagenet():
    """torchvision VGG-19 with the pinned IMAGENET1K_V1 weights (built as torchvision builds it)."""
    from torchvision.models import vgg19
    sd = load_hub_weights(VGG19)       # verified first; its file bytes are freed before the model exists
    model = vgg19(weights=None, init_weights=False)   # what torchvision does when given weights
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    check_layout(sd, expected, f"VGG-19 weights {hub_path(VGG19)}")
    model.load_state_dict(sd, strict=True)
    return model


def lpips_alex():
    """lpips.LPIPS(net='alex', version='0.1') with the pinned AlexNet backbone and linear weights."""
    import lpips
    installed = importlib.metadata.version("lpips")
    if installed != LPIPS_VERSION:
        raise PretrainedWeightsError(f"lpips {installed} is installed; the pinned LPIPS weights and layout "
                                     f"are for lpips {LPIPS_VERSION}")
    backbone = load_hub_weights(ALEXNET)   # verified first (loading draws no random numbers)
    check_layout(backbone, ALEXNET_LAYOUT, f"AlexNet weights {hub_path(ALEXNET)}")
    # same constructors as LPIPS(net='alex'), without letting lpips / torchvision load any file
    model = lpips.LPIPS(net="alex", version="0.1", pretrained=False, pnet_rand=True, verbose=False)
    targets = {}
    for s in range(1, 6):
        for idx, module in getattr(model.net, f"slice{s}").named_children():
            for name, p in module.named_parameters(recurse=False):
                targets[f"features.{idx}.{name}"] = p
    feats = {k: v for k, v in backbone.items() if k.startswith("features.")}
    _copy_checked(targets, feats, "LPIPS AlexNet backbone (lpips slices vs. AlexNet features)")

    path = lpips_linear_path()
    linear = _restricted_state_dict(_verified_bytes(path, LPIPS_ALEX_LINEAR, "LPIPS linear weights"), path)
    check_layout(linear, LPIPS_LINEAR_LAYOUT, f"LPIPS linear weights {path}")
    _copy_checked({k: getattr(model, k.split(".")[0]).model[1].weight for k in LPIPS_LINEAR_LAYOUT},
                  linear, "LPIPS linear layers")
    return model.eval()
