"""
Train ViewNet, the axial / coronal / sagittal detector, from brain volumes.

Plane labels come from the axis along which each volume is sliced. The split is
made by volume, so no scan contributes to both training and validation.

Usage:
    python train_view_classifier.py --volumes data/processed/adni/volumes --out checkpoints
"""
import argparse, glob, os, random, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
import nibabel as nib

VIEWS = ["axial", "coronal", "sagittal"]      # fixed order (matches the server)
IMG = 128
SLICES_PER_AXIS = 6
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ViewNet(nn.Module):                     # must match server/viewdetect.py
    def __init__(self, n_classes=3):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64),
                                      nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def to_uint8(sl):
    sl = np.asarray(sl, dtype=np.float32)
    lo, hi = np.percentile(sl, (1, 99))
    return (np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def slices_from_volume(path):
    try:
        vol = nib.as_closest_canonical(nib.load(path))
        arr = np.squeeze(np.asarray(vol.get_fdata(), dtype=np.float32))
        if arr.ndim != 3:
            return []
    except Exception:
        return []
    out = []
    axis_view = {0: "sagittal", 1: "coronal", 2: "axial"}   # RAS+ canonical
    for axis, view in axis_view.items():
        n = arr.shape[axis]; c = n // 2
        for i in np.clip(np.linspace(c - n // 6, c + n // 6, SLICES_PER_AXIS).astype(int), 0, n - 1):
            sl = np.take(arr, int(i), axis=axis)
            if sl.std() > 1e-3:
                out.append((to_uint8(sl), view))
    return out


class DS(Dataset):
    def __init__(self, items, train=False):
        self.items, self.train = items, train
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        img8, view = self.items[k]
        im = Image.fromarray(img8, "L").resize((IMG, IMG), Image.BILINEAR)
        if self.train and random.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)   # plane-preserving
        a = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(a)[None], VIEWS.index(view)


@torch.no_grad()
def evaluate(model, loader):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(DEVICE)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    return balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", required=True, help="folder of .nii/.nii.gz volumes")
    ap.add_argument("--out", required=True, help="folder to save view_classifier.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max_volumes", type=int, default=200)
    a = ap.parse_args()

    print("Device:", DEVICE)
    vols = glob.glob(os.path.join(a.volumes, "*.nii.gz")) + glob.glob(os.path.join(a.volumes, "*.nii"))
    random.shuffle(vols); vols = vols[:a.max_volumes]
    print(f"Found {len(vols)} volumes in {a.volumes}")
    if not vols:
        raise SystemExit("No .nii/.nii.gz volumes found -- check --volumes path.")
    # SUBJECT-LEVEL split: no volume's slices appear in both train and val
    random.shuffle(vols)
    kv = max(1, int(0.85 * len(vols)))
    train_vols, val_vols = vols[:kv], vols[kv:]
    def build(vlist, tag):
        items = []
        for i, v in enumerate(vlist):
            items += slices_from_volume(v)
            if (i + 1) % 25 == 0:
                print(f"  [{tag}] sliced {i+1}/{len(vlist)} -> {len(items)} images")
        return items
    tr = build(train_vols, "train"); va = build(val_vols, "val")
    random.shuffle(tr); random.shuffle(va)
    print("Train slice counts:", {v: sum(1 for _, vv in tr if vv == v) for v in VIEWS})
    print("Val   slice counts:", {v: sum(1 for _, vv in va if vv == v) for v in VIEWS})
    tl = DataLoader(DS(tr, train=True), batch_size=64, shuffle=True)
    vl = DataLoader(DS(va), batch_size=64)

    model = ViewNet(len(VIEWS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        vb = evaluate(model, vl)
        if vb > best:
            best = vb; best_state = {k2: v2.detach().cpu().clone() for k2, v2 in model.state_dict().items()}
        print(f"  ep{ep+1:02d} valBAcc={vb:.3f} best={best:.3f} ({time.time()-t0:.0f}s)")

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "view_classifier.pt")
    torch.save({"model": best_state, "class_names": VIEWS, "img_size": IMG,
                "val_balanced_accuracy": float(best)}, path)
    print(f"\nSaved {path}  (val bAcc {best:.3f})")


if __name__ == "__main__":
    main()
