"""
Imaging-plane detection (axial, coronal or sagittal) from image content.

Order of evidence:
  1. High top-bottom symmetry of the head mask indicates an axial slice.
  2. Low left-right symmetry with moderate top-bottom symmetry indicates a
     sagittal slice.
  3. Otherwise a small convolutional network (ViewNet) is consulted, and the
     slice is treated as coronal unless an axial call is also corroborated.

The thresholds were set on a small number of public sample slices, so they are
a heuristic and should be re-checked for any new data source. Left and right
sagittal views are not distinguished.
"""
import os
import re

import numpy as np
from PIL import Image

import config

try:
    import torch
    import torch.nn as nn
    _TORCH = True
except Exception:
    _TORCH = False

VIEWS = ["axial", "coronal", "sagittal"]
VIEW_LONG = {"axial": "Axial (top)", "coronal": "Coronal (front)",
             "sagittal": "Sagittal (side)"}

SAG_LR_MAX = 0.73      # left-right symmetry below this suggests sagittal
SAG_TB_MAX = 0.70      # ... only if top-bottom symmetry is also below this
AX_TB_MIN = 0.82       # top-bottom symmetry at or above this suggests axial

_NAME_HINTS = [
    (r"sag", "sagittal"), (r"sagittal", "sagittal"),
    (r"cor", "coronal"), (r"coronal", "coronal"),
    (r"\btra\b|tra_|_tra|trans", "axial"),
    (r"\bax\b|ax_|_ax|axial|axi", "axial"),
]


if _TORCH:
    class ViewNet(nn.Module):
        """Three convolution blocks, global pooling and a linear head."""

        def __init__(self, n_classes=3):
            super().__init__()

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                     nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.MaxPool2d(2))

            self.features = nn.Sequential(block(1, 16), block(16, 32),
                                          block(32, 64),
                                          nn.AdaptiveAvgPool2d(1))
            self.head = nn.Linear(64, n_classes)

        def forward(self, x):
            return self.head(self.features(x).flatten(1))


class _ViewClassifier:
    def __init__(self, path):
        self.model = None
        self.classes = VIEWS
        if _TORCH and os.path.isfile(path):
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
                self.classes = state.get("class_names", VIEWS)
                self.model = ViewNet(len(self.classes)).eval()
                self.model.load_state_dict(state.get("model", state),
                                           strict=False)
            except Exception as error:
                print(f"  warning: view classifier not loaded: {error}")
                self.model = None

    def ready(self):
        return self.model is not None

    def predict(self, pil_img):
        grey = pil_img.convert("L").resize((128, 128), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(grey, dtype=np.float32) / 255.0)
        with torch.no_grad():
            p = torch.softmax(self.model(x[None, None]), 1)[0].numpy()
        i = int(p.argmax())
        return self.classes[i], float(p[i])


_CLF = _ViewClassifier(os.path.join(config.CKPT_DIR, "view_classifier.pt"))


def mask_metrics(pil_img):
    """Left-right and top-bottom overlap of the head mask with its mirror."""
    grey = np.asarray(pil_img.convert("L").resize((160, 160)),
                      dtype=np.float32)
    threshold = grey.mean() + 0.25 * grey.std()
    mask = grey > max(threshold, 1)
    if mask.sum() < 50:
        return None
    total = mask.sum() + 1e-6
    lr = float(np.logical_and(mask, mask[:, ::-1]).sum() / total)
    tb = float(np.logical_and(mask, mask[::-1, :]).sum() / total)
    return {"lr": lr, "tb": tb}


def _result(view, confidence, method):
    return {"view": view, "long": VIEW_LONG[view],
            "confidence": round(confidence, 3), "method": method}


def _filename_hint(filename):
    if config.USE_FILENAME_HINT:
        name = (filename or "").lower()
        for pattern, view in _NAME_HINTS:
            if re.search(pattern, name):
                return view
    return None


def detect_view(pil_img, filename=""):
    m = mask_metrics(pil_img)
    clf = None
    if _CLF.ready():
        try:
            clf = _CLF.predict(pil_img)
        except Exception:
            clf = None

    # 1. Axial by geometry.
    if m is not None and m["tb"] >= AX_TB_MIN:
        confidence, method = min(0.95, 0.55 + (m["tb"] - AX_TB_MIN)), "geometry"
        if clf and clf[0] == "axial":
            confidence = max(confidence, clf[1])
            method = "classifier+geometry"
        return _result("axial", confidence, method)

    # 2. Sagittal by geometry.
    if m is not None and m["lr"] < SAG_LR_MAX and m["tb"] < SAG_TB_MAX:
        confidence = min(0.95, 0.60 + (SAG_LR_MAX - m["lr"]))
        method = "geometry"
        if clf and clf[0] == "sagittal":
            confidence = max(confidence, clf[1])
            method = "classifier+geometry"
        return _result("sagittal", confidence, method)

    # 3. Symmetric slice: ViewNet with a guard on the axial class.
    if clf:
        view, confidence = clf
        if view == "coronal":
            return _result("coronal", confidence, "classifier")
        if (view == "axial" and confidence >= 0.85
                and _filename_hint(filename) == "axial"):
            return _result("axial", confidence, "classifier+filename")
        return _result("coronal", confidence, "classifier+geometry")

    # 4. No network available.
    hint = _filename_hint(filename)
    if hint:
        return _result(hint, 0.9, "filename")
    return _result("coronal", m["tb"] if m else 0.50, "geometry")
