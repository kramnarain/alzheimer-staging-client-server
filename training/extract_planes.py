"""
Re-slice cleaned volumes into axial, coronal and sagittal training sets, reusing
the subject split and labels encoded in an existing slice tree.

    <out>/<cohort>_<plane>/slices/<split>/<label>/<subject>_s<i>.png

By default each slice is written in array order, which reproduces the training
data used for the reported checkpoints. For volumes stored in RAS orientation
this places the head on its side; pass --upright to rotate every slice so that
the superior (or anterior) direction points to the top of the image.

Usage:
    python extract_planes.py --src data/processed/adni --cohort adni --out data/planes
"""
import argparse, glob, os, re
import numpy as np
from PIL import Image

IMG = 224
FRACS = [0.45, 0.50, 0.55]                 # same hippocampal band as the coronal model
PLANE_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}   # RAS+ canonical


def load_volume(path):
    import nibabel as nib
    vol = nib.as_closest_canonical(nib.load(path))
    arr = np.squeeze(np.asarray(vol.get_fdata(), dtype=np.float32))
    return arr if arr.ndim == 3 else None


def to_uint8(sl):
    lo, hi = np.percentile(sl, (1, 99))
    sl = np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1) * 255.0
    return sl.astype(np.uint8)


def label_map_from_slices(slices_dir):
    """subject_id -> (split, label) from <split>/<label>/<sid>_s*.png filenames."""
    m = {}
    for split in ("train", "val", "test"):
        sd = os.path.join(slices_dir, split)
        if not os.path.isdir(sd):
            continue
        for label in os.listdir(sd):
            ld = os.path.join(sd, label)
            if not os.path.isdir(ld):
                continue
            for f in glob.glob(os.path.join(ld, "*.png")):
                sid = re.sub(r"_s\d+$", "", os.path.splitext(os.path.basename(f))[0])
                m[sid] = (split, label)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="processed cohort folder with volumes/ and slices/")
    ap.add_argument("--volumes", default="", help="volumes dir (if not <src>/volumes)")
    ap.add_argument("--slices", default="", help="coronal slices dir (if not <src>/slices)")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--planes", default="axial,coronal,sagittal",
                    help="comma list from axial,coronal,sagittal")
    ap.add_argument("--upright", action="store_true",
                    help="rotate slices 90 degrees to display orientation")
    a = ap.parse_args()

    vol_dir = a.volumes or os.path.join(a.src, "volumes")
    sli_dir = a.slices or os.path.join(a.src, "slices")
    if not os.path.isdir(vol_dir):
        raise SystemExit(f"no volumes dir: {vol_dir}\n(point --volumes at your <cohort>/volumes)")
    if not os.path.isdir(sli_dir):
        raise SystemExit(f"no slices dir: {sli_dir}\n(point --slices at your coronal <cohort>/slices)")
    planes = [p.strip() for p in a.planes.split(",") if p.strip() in PLANE_AXIS]

    labels = label_map_from_slices(sli_dir)
    print(f"label map: {len(labels)} subjects from {sli_dir}")
    vols = glob.glob(os.path.join(vol_dir, "*.nii.gz")) + glob.glob(os.path.join(vol_dir, "*.nii"))
    print(f"volumes: {len(vols)} in {vol_dir}")

    written = {p: 0 for p in planes}
    skipped = 0
    for vp in vols:
        sid = os.path.basename(vp)
        for ext in (".nii.gz", ".nii"):
            if sid.endswith(ext):
                sid = sid[:-len(ext)]; break
        if sid not in labels:
            skipped += 1; continue
        split, label = labels[sid]
        arr = load_volume(vp)
        if arr is None:
            skipped += 1; continue
        for plane in planes:
            ax = PLANE_AXIS[plane]
            n = arr.shape[ax]
            out_dir = os.path.join(a.out, f"{a.cohort}_{plane}", "slices", split, label)
            os.makedirs(out_dir, exist_ok=True)
            for i, fr in enumerate(FRACS):
                k = int(round(fr * (n - 1)))
                sl = np.take(arr, k, axis=ax)
                if a.upright:
                    sl = np.rot90(sl)
                if sl.std() < 1e-3:
                    continue
                img = Image.fromarray(to_uint8(sl), "L").resize((IMG, IMG), Image.BILINEAR)
                img.save(os.path.join(out_dir, f"{sid}_s{i}.png"))
                written[plane] += 1

    print("\nDONE")
    for p in planes:
        print(f"  {a.cohort}_{p}: {written[p]} slices  ->  {os.path.join(a.out, a.cohort+'_'+p)}")
    if skipped:
        print(f"  ({skipped} volumes skipped: no matching label, or unreadable)")


if __name__ == "__main__":
    main()
