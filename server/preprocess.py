"""
Two-dimensional cleaning of an uploaded picture.

A picture is treated as already prepared when it is greyscale, square, close to
224 x 224 pixels and contrast stretched. Otherwise it is converted to greyscale,
centre cropped, contrast windowed and resized. Volumetric steps (bias-field
correction, registration, skull-stripping) need the 3-D scan and belong to the
offline data preparation, which is not part of this repository.
"""
import base64
import io

import numpy as np
from PIL import Image, ImageOps

import config

try:
    import torch
    _TORCH = True
except Exception:
    _TORCH = False


def _saturation(image):
    """Mean colour saturation in [0, 1]; values near 0 mean greyscale."""
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    high, low = a.max(axis=2), a.min(axis=2)
    return float(np.mean((high - low) / (high + 1e-6)))


def needs_cleaning(pil_img):
    """Return (decision, reasons). The reasons are shown to the user."""
    reasons = []
    width, height = pil_img.size
    if pil_img.mode not in ("L", "LA") and _saturation(pil_img) > 0.06:
        reasons.append("image has colour (expected greyscale MRI)")
    if abs(width - height) > 2:
        reasons.append(f"not square ({width}x{height})")
    if not (200 <= width <= 260 and 200 <= height <= 260):
        reasons.append(f"size {width}x{height} is not ~224x224")
    grey = np.asarray(pil_img.convert("L"), dtype=np.float32)
    low, high = np.percentile(grey, (1, 99))
    if (high - low) < 140:
        reasons.append("low contrast (not stretched)")
    return len(reasons) > 0, reasons


def clean_2d(pil_img):
    """Greyscale, centre crop, 1-99 percentile window, resize."""
    grey = pil_img.convert("L")
    width, height = grey.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    grey = grey.crop((left, top, left + side, top + side))

    a = np.asarray(grey, dtype=np.float32)
    low, high = np.percentile(a, (1, 99))
    a = np.clip((a - low) / (high - low + 1e-6), 0, 1) * 255.0
    grey = Image.fromarray(a.astype(np.uint8))
    grey = ImageOps.autocontrast(grey, cutoff=1)
    return grey.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)


def to_model_input(grey_224):
    """Greyscale image to a normalised (3, H, W) tensor."""
    a = np.asarray(grey_224.convert("L"), dtype=np.float32) / 255.0
    a = np.stack([a, a, a], axis=0)
    mean = np.array(config.NORM_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(config.NORM_STD, dtype=np.float32)[:, None, None]
    a = (a - mean) / std
    return torch.from_numpy(a) if _TORCH else a


def prepare(pil_img):
    """Decide, clean if required, and build the model input."""
    was_cleaned, reasons = needs_cleaning(pil_img)
    if was_cleaned:
        clean = clean_2d(pil_img)
    else:
        clean = pil_img.convert("L").resize(
            (config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
    return {"tensor": to_model_input(clean), "clean_img": clean,
            "was_cleaned": was_cleaned, "reasons": reasons}


def pil_to_base64_png(pil_img):
    """Encode an image as a data URL for the web page."""
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
