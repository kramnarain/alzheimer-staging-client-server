"""
Model definitions, checkpoint loading and ensemble inference.

MambAD is a compact bidirectional state-space classifier. ConvNeXt-Tiny and
CoAtNet-0 are built through the timm library. When no checkpoint is found the
classifier runs in DEMO mode and returns a labelled placeholder.
"""
import glob
import hashlib
import math
import os

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except Exception:                      # without torch only DEMO mode is possible
    _TORCH = False

import config


if _TORCH:
    class SelectiveSSM(nn.Module):
        """Selective state-space layer with a plain PyTorch scan."""

        def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.d_model, self.d_state = d_model, d_state
            self.d_inner = expand * d_model
            self.dt_rank = max(1, math.ceil(d_model / 16))
            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                    groups=self.d_inner, padding=d_conv - 1)
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state,
                                    bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            A = torch.arange(1, d_state + 1,
                             dtype=torch.float32).repeat(self.d_inner, 1)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        def _scan(self, x, dt, B, C):
            batch, length, width = x.shape
            A = -torch.exp(self.A_log.float())
            dA = torch.exp(dt.unsqueeze(-1) * A)              # discretised A
            dBx = dt.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)
            h = torch.zeros(batch, width, self.d_state,
                            device=x.device, dtype=x.dtype)
            outputs = []
            for t in range(length):
                h = dA[:, t] * h + dBx[:, t]
                outputs.append(torch.einsum("bdn,bn->bd", h, C[:, t]))
            return torch.stack(outputs, dim=1) + x * self.D

        def forward(self, x):
            length = x.shape[1]
            xs, gate = self.in_proj(x).chunk(2, dim=-1)
            xs = self.conv1d(xs.transpose(1, 2))[:, :, :length].transpose(1, 2)
            xs = F.silu(xs).float()
            dt, B, C = torch.split(
                self.x_proj(xs), [self.dt_rank, self.d_state, self.d_state],
                dim=-1)
            dt = F.softplus(self.dt_proj(dt))
            y = self._scan(xs, dt, B, C)
            return self.out_proj(y.to(gate.dtype) * F.silu(gate))

    class BiMambaBlock(nn.Module):
        """Forward and reversed scans added to a residual connection."""

        def __init__(self, d_model, d_state=16, expand=2):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.fwd = SelectiveSSM(d_model, d_state=d_state, expand=expand)
            self.bwd = SelectiveSSM(d_model, d_state=d_state, expand=expand)

        def forward(self, x):
            h = self.norm(x)
            return x + self.fwd(h) + self.bwd(h.flip(1)).flip(1)

    class MambAD(nn.Module):
        def __init__(self, num_classes=3, img_size=224, patch_size=32,
                     dim=192, depth=4, d_state=16, expand=2, in_chans=3):
            super().__init__()
            self.patch_embed = nn.Conv2d(in_chans, dim, patch_size, patch_size)
            n_patches = (img_size // patch_size) ** 2
            self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, dim))
            self.blocks = nn.ModuleList(
                [BiMambaBlock(dim, d_state=d_state, expand=expand)
                 for _ in range(depth)])
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, num_classes)

        def forward(self, x):
            x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
            for block in self.blocks:
                x = block(x)
            return self.head(self.norm(x).mean(dim=1))


def _build(name, num_classes=None):
    n = num_classes or config.NUM_CLASSES
    if name == "mambad":
        return MambAD(num_classes=n, patch_size=32, dim=192, depth=4,
                      d_state=16)
    if name in ("convnext", "coatnet"):
        import timm
        timm_name = {"convnext": "convnext_tiny",
                     "coatnet": "coatnet_0_rw_224"}[name]
        return timm.create_model(timm_name, pretrained=False, num_classes=n)
    raise ValueError(f"Unknown model '{name}'")


PLANES = {"axial", "coronal", "sagittal"}


def _parse_checkpoint_name(basename):
    """ckpt_<arch>_<cohort>[_<plane>].pt -> (arch, cohort, plane)."""
    if not (basename.startswith("ckpt_") and basename.endswith(".pt")):
        return None, None, None
    parts = basename[5:-3].split("_")
    if len(parts) < 2:
        return None, None, None
    if parts[-1] in PLANES:
        return parts[0], "_".join(parts[1:-1]), parts[-1]
    return parts[0], "_".join(parts[1:]), "coronal"


class Classifier:
    """Single model or validation-weighted ensemble, grouped by plane."""

    def __init__(self):
        self.mode = "demo"
        self.device = "cuda" if (_TORCH and torch.cuda.is_available()) else "cpu"
        self.groups = {}        # plane -> [{model, arch, val_bacc, classes}]
        notes = []

        paths = []
        if _TORCH and os.path.isdir(config.CKPT_DIR):
            paths = sorted(glob.glob(os.path.join(config.CKPT_DIR, "ckpt_*.pt")))
        for path in paths:
            arch, cohort, plane = _parse_checkpoint_name(os.path.basename(path))
            if arch is None or cohort != config.DEPLOY_COHORT:
                continue
            if config.MAMBAD_ONLY and arch != "mambad":
                continue
            self._add(path, arch, plane, notes)

        if not self.groups and _TORCH and os.path.isfile(config.CHECKPOINT_PATH):
            self._add(config.CHECKPOINT_PATH, config.MODEL_NAME, "coronal",
                      notes)

        if self.groups.get("coronal"):
            self.mode = "loaded"
            label = ("Loaded MambAD (single-model): " if config.MAMBAD_ONLY
                     else "Loaded ensemble: ")
            self._note = label + ", ".join(notes)
        else:
            self._note = ("No coronal model found; running in DEMO mode "
                          "(placeholder predictions).")

    def _add(self, path, arch, plane, notes):
        info = self._load(path, arch)
        if info:
            info["arch"] = arch
            self.groups.setdefault(plane, []).append(info)
            notes.append(f"{arch}/{plane}({info['val_bacc']:.2f})")

    def _load(self, path, arch):
        try:
            # weights_only refuses to run code stored inside a checkpoint.
            state = torch.load(path, map_location=self.device,
                               weights_only=True)
            meta = state if isinstance(state, dict) else {}
            classes = meta.get("class_names")
            val_bacc = float(meta.get("val_balanced_accuracy", 0.45))
            weights = state
            for key in ("model", "state_dict", "model_state_dict"):
                if key in meta:
                    weights = meta[key]
                    break
            n = len(classes) if classes else None
            if n is None:
                heads = ("head.weight", "fc.weight", "classifier.weight")
                for key, value in weights.items():
                    if key.endswith(heads):
                        n = int(value.shape[0])
                        break
                n = n or config.NUM_CLASSES
            classes = list(classes) if classes else config.CLASS_NAMES[:n]
            model = _build(arch, num_classes=n).to(self.device).eval()
            result = model.load_state_dict(weights, strict=False)
            if result.missing_keys or result.unexpected_keys:
                print(f"  warning: {os.path.basename(path)} has "
                      f"{len(result.missing_keys)} missing and "
                      f"{len(result.unexpected_keys)} unexpected weights")
            return {"model": model, "classes": classes, "val_bacc": val_bacc}
        except Exception as error:
            print(f"  warning: could not load {os.path.basename(path)}: {error}")
            return None

    @property
    def note(self):
        return self._note

    @property
    def views(self):
        return list(self.groups.keys())

    def _infer(self, model, tensor):
        inputs = [tensor]
        if config.ENSEMBLE_TTA:
            inputs.append(torch.flip(tensor, dims=[-1]))      # left-right flip
        outputs = []
        with torch.no_grad():
            for x in inputs:
                logits = model(x.unsqueeze(0).to(self.device))
                outputs.append(torch.softmax(logits, dim=1)[0].cpu().numpy())
        return np.mean(outputs, axis=0)

    @staticmethod
    def _weights(members):
        weights = []
        for member in members:
            w = max(member["val_bacc"] - config.WEIGHT_FLOOR_BACC, 0.0)
            if member["arch"] == "mambad":
                w *= config.MAMBAD_PRIOR
            weights.append(w)
        if sum(weights) <= 0:
            weights = [1.0] * len(members)
        total = sum(weights)
        return [w / total for w in weights]

    def predict(self, tensor, view="coronal"):
        """Return (probs, index, scored_plane, off_plane, classes, members)."""
        if self.mode != "loaded":
            return self._demo(tensor, view)
        if config.CORONAL_ONLY_SCORING:
            scored = "coronal"
            off_plane = view != "coronal"
        else:
            scored = view if view in self.groups else "coronal"
            off_plane = scored != view
        group = self.groups[scored]
        classes = group[0]["classes"]
        members = [m for m in group if m["classes"] == classes]
        probs = np.zeros(len(classes), dtype=np.float64)
        summary = []
        for member, w in zip(members, self._weights(members)):
            probs += w * self._infer(member["model"], tensor)
            summary.append({"arch": member["arch"],
                            "weight": round(float(w), 3),
                            "val_bacc": round(float(member["val_bacc"]), 3)})
        return (probs.tolist(), int(probs.argmax()), scored, off_plane,
                classes, summary)

    def _demo(self, tensor, view):
        array = tensor.detach().cpu().numpy() if _TORCH else tensor
        digest = hashlib.sha256(
            np.ascontiguousarray(array).round(3).tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
        logits = rng.normal(0, 1.2, size=config.NUM_CLASSES)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return (probs.tolist(), int(probs.argmax()), "coronal (demo)",
                view != "coronal", list(config.CLASS_NAMES),
                [{"arch": "demo", "weight": 1.0, "val_bacc": 0.0}])
