"""
Train the staging classifiers (MambAD, ConvNeXt-Tiny, CoAtNet-0) on 2-D slices.

Expected layout, one folder per cohort and plane:
    <input root>/<cohort>/slices/<train|val|test>/<CN|MCI|AD>/*.png

The best epoch by slice-level validation balanced accuracy is saved as
ckpt_<model>_<cohort>.pt, and that score is stored inside the checkpoint because
the server uses it to weight the ensemble. ConvNeXt and CoAtNet download
ImageNet weights through timm. Written for a single-GPU notebook session; set
AD_INPUT_ROOT and AD_OUT_DIR to run elsewhere.
"""
import os, re, glob, math, random, time, json, zipfile
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.metrics import balanced_accuracy_score, f1_score

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
MODELS      = ["mambad", "convnext", "coatnet"]
PRETRAIN_MAMBAD_ON = "kaggle"   # cohort used to warm-start MambAD if present ("" disables)
INPUT_ROOT  = os.environ.get("AD_INPUT_ROOT", "/kaggle/input")
OUT_DIR     = os.environ.get("AD_OUT_DIR", "/kaggle/working")
IMG_SIZE    = 224
BATCH       = 16                  # limited by the memory of the plain scan
EPOCHS      = 80
PATIENCE    = 20
LR          = 5e-4               # learning rate for training from scratch
WEIGHT_DECAY = 0.05
LABEL_SMOOTH = 0.1
SEED        = 42
NUM_WORKERS = 2

# Optional: {"cohort name": "folder"} to bypass auto-discovery.
COHORT_OVERRIDE = {}

# True trains CN against AD only (the middle class is dropped).
BINARY_CN_AD = False

# Label order used by the server.
CLASS_ORDER_3 = ["CN", "MCI", "AD"]

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ==========================================================================
# MambAD
# ==========================================================================
class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = expand * d_model
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        dt_min, dt_max, dt_init_floor = 1e-3, 1e-1, 1e-4
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _scan(self, x, dt, B, C):
        b, l, di = x.shape
        A = -torch.exp(self.A_log.float())
        dA = torch.exp(dt.unsqueeze(-1) * A)
        dBx = dt.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)
        h = torch.zeros(b, di, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(l):
            h = dA[:, t] * h + dBx[:, t]
            ys.append(torch.einsum("bdn,bn->bd", h, C[:, t]))
        return torch.stack(ys, dim=1) + x * self.D

    def forward(self, x):
        b, l, _ = x.shape
        xs, z = self.in_proj(x).chunk(2, dim=-1)
        xs = self.conv1d(xs.transpose(1, 2))[:, :, :l].transpose(1, 2)
        xs = F.silu(xs)
        with torch.amp.autocast("cuda", enabled=False):
            xs32 = xs.float()
            dt, Bm, Cm = torch.split(self.x_proj(xs32),
                                     [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt))
            y = self._scan(xs32, dt, Bm, Cm)
        return self.out_proj(y.to(z.dtype) * F.silu(z))


class BiMambaBlock(nn.Module):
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
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [BiMambaBlock(dim, d_state=d_state, expand=expand) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x).mean(dim=1))


def build_model(name, num_classes):
    if name == "mambad":
        return MambAD(num_classes=num_classes, patch_size=32, dim=192, depth=4, d_state=16)
    if name == "convnext":
        import timm
        return timm.create_model("convnext_tiny", pretrained=True, num_classes=num_classes)
    if name == "coatnet":
        import timm
        return timm.create_model("coatnet_0_rw_224", pretrained=True, num_classes=num_classes)
    raise ValueError(name)


# ==========================================================================
# Data: auto-discovery of cohorts under the input root
# ==========================================================================
SPLIT_ALIASES = {"train": ["train"], "val": ["val", "valid", "validation"],
                 "test": ["test", "testing"]}

def _find_split_dir(base, split):
    for a in SPLIT_ALIASES[split]:
        p = os.path.join(base, a)
        if os.path.isdir(p):
            return p
    return None

def _cohort_bases(root):
    """Yield (name, base_dir) where base_dir has train/ (val/) with class subdirs."""
    found = {}
    for dirpath, dirnames, _ in os.walk(root):
        tr = _find_split_dir(dirpath, "train")
        if tr and any(os.path.isdir(os.path.join(tr, d)) for d in os.listdir(tr)):
            # name = the folder just above 'slices' if present, else this folder
            parts = dirpath.replace(root, "").strip("/").split("/")
            name = None
            if "slices" in parts:
                i = parts.index("slices")
                name = parts[i - 1] if i > 0 else parts[0]
            if not name:
                name = parts[-1] if parts else os.path.basename(dirpath)
            name = name.lower()
            if name not in found:
                found[name] = dirpath
    return found

def discover_cohorts():
    if COHORT_OVERRIDE:
        return dict(COHORT_OVERRIDE)
    if not os.path.isdir(INPUT_ROOT):
        print(f"!! {INPUT_ROOT} not found")
        return {}
    cohorts = _cohort_bases(INPUT_ROOT)
    return cohorts

def index_split(base, split):
    d = _find_split_dir(base, split)
    if not d:
        return [], []
    labels = sorted([x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))])
    files, ys = [], []
    for li, lab in enumerate(labels):
        for ext in ("png", "jpg", "jpeg"):
            for f in glob.glob(os.path.join(d, lab, f"*.{ext}")):
                files.append(f); ys.append(lab)
    return files, ys


class SliceDS(Dataset):
    def __init__(self, files, ys, label_to_idx, train=False):
        self.files, self.ys, self.l2i = files, ys, label_to_idx
        aug = [transforms.RandomHorizontalFlip()] if train else []
        self.tf = transforms.Compose([transforms.Grayscale(3)] + aug + [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("L")
        return self.tf(img), self.l2i[self.ys[i]]


def class_weights(ys, label_to_idx):
    n = len(label_to_idx)
    counts = np.bincount([label_to_idx[y] for y in ys], minlength=n).astype(np.float32)
    w = counts.sum() / (n * np.clip(counts, 1, None))
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


# ==========================================================================
# TRAIN
# ==========================================================================
@torch.no_grad()
def evaluate(model, loader):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")):
            out = model(x)
        ps.append(out.argmax(1).cpu().numpy()); ys.append(y.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    return balanced_accuracy_score(y, p), f1_score(y, p, average="macro")


def train_cohort(cohort, base, model_name, init_body=None):
    tr_f, tr_y = index_split(base, "train")
    va_f, va_y = index_split(base, "val")
    if BINARY_CN_AD:                       # keep only CN and AD (drop MCI)
        def _keep(F, Y): 
            pairs = [(f, y) for f, y in zip(F, Y) if y in ("CN", "AD")]
            return ([p[0] for p in pairs], [p[1] for p in pairs])
        tr_f, tr_y = _keep(tr_f, tr_y); va_f, va_y = _keep(va_f, va_y)
    if not va_f:                      # no val split -> carve 15% off train
        idx = np.arange(len(tr_f)); np.random.shuffle(idx)
        k = max(1, int(0.15 * len(idx)))
        va_f = [tr_f[i] for i in idx[:k]]; va_y = [tr_y[i] for i in idx[:k]]
        tr_f = [tr_f[i] for i in idx[k:]]; tr_y = [tr_y[i] for i in idx[k:]]
    labels = sorted(set(tr_y) | set(va_y))
    if set(labels) == set(CLASS_ORDER_3):
        labels = CLASS_ORDER_3
    elif set(labels) == {"CN", "AD"}:
        labels = ["CN", "AD"]
    l2i = {l: i for i, l in enumerate(labels)}
    print(f"\n=== {cohort} | {model_name} | classes={labels} "
          f"| train={len(tr_f)} val={len(va_f)} ===")

    tl = DataLoader(SliceDS(tr_f, tr_y, l2i, train=True), batch_size=BATCH,
                    shuffle=True, num_workers=NUM_WORKERS, drop_last=False)
    vl = DataLoader(SliceDS(va_f, va_y, l2i), batch_size=BATCH,
                    shuffle=False, num_workers=NUM_WORKERS)

    model = build_model(model_name, num_classes=len(labels)).to(DEVICE)
    if model_name == "mambad" and init_body is not None:
        model.load_state_dict(init_body, strict=False)   # transfer body; head reinit
        print("  (initialised MambAD from Kaggle-pretrained body)")
    lr = 1e-4 if model_name in ("convnext", "coatnet") else LR   # pretrained -> smaller LR
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss(weight=class_weights(tr_y, l2i),
                               label_smoothing=LABEL_SMOOTH)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda" and model_name != "mambad"))

    best, best_state, bad = -1.0, None, 0
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            if model_name == "mambad":                 # fp32 for the SSM scan
                loss = crit(model(x), y); loss.backward(); opt.step()
            else:
                with torch.autocast(DEVICE, enabled=(DEVICE == "cuda")):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        vb, vf = evaluate(model, vl)
        if vb > best:
            best, best_state, bad = vb, {k: v.detach().cpu().clone()
                                         for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        print(f"  ep{ep+1:02d} valBAcc={vb:.3f} valF1={vf:.3f} "
              f"best={best:.3f} ({time.time()-t0:.0f}s)")
        if bad >= PATIENCE:
            print(f"  early stop at epoch {ep+1}"); break

    # save deployment-compatible checkpoint (weights under 'model')
    ckpt_path = os.path.join(OUT_DIR, f"ckpt_{model_name}_{cohort}.pt")
    torch.save({"model": best_state,
                "arch": model_name,
                "cohort": cohort,
                "num_classes": len(labels),
                "class_names": labels,
                "img_size": IMG_SIZE,
                "norm_mean": MEAN, "norm_std": STD,
                "val_balanced_accuracy": float(best),
                "config": {"patch_size": 32, "dim": 192, "depth": 4, "d_state": 16}},
               ckpt_path)
    print(f"  saved -> {ckpt_path}  (val bAcc {best:.3f})")
    return {"cohort": cohort, "model": model_name, "classes": labels,
            "val_bacc": round(float(best), 4), "ckpt": os.path.basename(ckpt_path)}


def pretrain_mambad(base):
    """Train MambAD on an auxiliary cohort and return its weights as a warm start."""
    tr_f, tr_y = index_split(base, "train"); va_f, va_y = index_split(base, "val")
    if not va_f:
        idx = np.arange(len(tr_f)); np.random.shuffle(idx); k = max(1, int(0.15*len(idx)))
        va_f=[tr_f[i] for i in idx[:k]]; va_y=[tr_y[i] for i in idx[:k]]
        tr_f=[tr_f[i] for i in idx[k:]]; tr_y=[tr_y[i] for i in idx[k:]]
    labels = sorted(set(tr_y) | set(va_y)); l2i = {l:i for i,l in enumerate(labels)}
    print(f"\n=== PRETRAIN mambad on '{PRETRAIN_MAMBAD_ON}' | classes={labels} | train={len(tr_f)} ===")
    tl = DataLoader(SliceDS(tr_f, tr_y, l2i, train=True), batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
    vl = DataLoader(SliceDS(va_f, va_y, l2i), batch_size=BATCH, num_workers=NUM_WORKERS)
    model = build_model("mambad", num_classes=len(labels)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    best, best_state = -1.0, None
    for ep in range(min(EPOCHS, 25)):
        model.train()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        vb, _ = evaluate(model, vl)
        if vb > best:
            best = vb; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  pretrain ep{ep+1:02d} valBAcc={vb:.3f} best={best:.3f}")
    return best_state


def main():
    print("Device:", DEVICE)
    cohorts = discover_cohorts()
    if not cohorts:
        print("No cohorts discovered. Set AD_INPUT_ROOT or COHORT_OVERRIDE. "
              "Expected layout: <cohort>/slices/train/<label>/*.png")
        return
    print("Discovered cohorts:")
    for k, v in cohorts.items():
        print(f"  - {k}: {v}")

    pre_body = None
    if "mambad" in MODELS and PRETRAIN_MAMBAD_ON and PRETRAIN_MAMBAD_ON in cohorts:
        try:
            pre_body = pretrain_mambad(cohorts[PRETRAIN_MAMBAD_ON])
        except Exception as e:
            print(f"  !! MambAD pretraining failed: {e}")

    summary = []
    for model_name in MODELS:
        for cohort, base in cohorts.items():
            if cohort == PRETRAIN_MAMBAD_ON:
                continue                      # pretrain set is not a deliverable cohort
            try:
                init = pre_body if model_name == "mambad" else None
                summary.append(train_cohort(cohort, base, model_name, init_body=init))
            except Exception as e:
                print(f"  !! {cohort}/{model_name} failed: {e}")

    # write a summary + zip all checkpoints for one-click download
    with open(os.path.join(OUT_DIR, "retrain_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    zpath = os.path.join(OUT_DIR, "mambad_checkpoints.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in os.listdir(OUT_DIR):
            if fn.startswith("ckpt_") and fn.endswith(".pt"):
                z.write(os.path.join(OUT_DIR, fn), fn)
        z.write(os.path.join(OUT_DIR, "retrain_summary.json"), "retrain_summary.json")
    print("\n==== DONE ====")
    for s in summary:
        print(f"  {s['cohort']:10s} {s['model']:8s} valBAcc={s['val_bacc']} -> {s['ckpt']}")
    print(f"\nDownload: {zpath}  (Output tab)")


if __name__ == "__main__":
    main()
