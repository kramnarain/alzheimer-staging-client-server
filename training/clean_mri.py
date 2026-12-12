"""
Offline preparation of raw T1-weighted volumes.

For each subject: N4 bias-field correction, affine registration to the MNI152
template, skull-stripping with the template brain mask, intensity
standardisation, a 128 x 128 x 128 volume and three coronal slices at relative
depths 0.45, 0.50 and 0.55. Subjects are split 70/15/15 at subject level.

Output:
    <out>/<cohort>/volumes/<subject>.nii.gz
    <out>/<cohort>/slices/<train|val|test>/<CN|MCI|AD>/<subject>_s<i>.png

Input, one of:
    --src <root>       with <root>/<CN|MCI|AD>/<subject>.(nii|nii.gz|img)
    --labels file.csv  with columns subject_id,label,path

Check the orientation of the saved slices by eye before training: array axes are
written as stored, and the displayed rotation depends on the source orientation.

Usage:
    python clean_mri.py --src data/raw --cohort adni --out data/processed
"""
import argparse, csv, glob, os, random, tempfile
from collections import defaultdict
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from PIL import Image
from scipy.ndimage import zoom

IMG_SIZE   = 224
SLICE_FRACS = [0.45, 0.50, 0.55]     # hippocampal band
PLANE_AXIS = 1                        # coronal (RAS+ canonical)
VOL_SHAPE_3D = (128, 128, 128)
SPLIT_RATIOS = (0.70, 0.15, 0.15)
SEED = 42
MNI_RES = 2
random.seed(SEED); np.random.seed(SEED)

_MNI = {"tpl": None, "mask": None}
def _get_mni():
    if _MNI["tpl"] is None:
        from nilearn.datasets import load_mni152_template, load_mni152_brain_mask
        td = tempfile.mkdtemp()
        tp = os.path.join(td, "t.nii.gz"); mp = os.path.join(td, "m.nii.gz")
        nib.save(load_mni152_template(resolution=MNI_RES), tp)
        nib.save(load_mni152_brain_mask(resolution=MNI_RES), mp)
        _MNI["tpl"] = sitk.ReadImage(tp, sitk.sitkFloat32)
        _MNI["mask"] = sitk.ReadImage(mp, sitk.sitkFloat32)
    return _MNI["tpl"], _MNI["mask"]

def n4(img):
    img = sitk.Cast(img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    sh, msh = sitk.Shrink(img, [2,2,2]), sitk.Shrink(mask, [2,2,2])
    c = sitk.N4BiasFieldCorrectionImageFilter(); c.SetMaximumNumberOfIterations([20,20,10])
    c.Execute(sh, msh)
    return sitk.Cast(img / sitk.Exp(c.GetLogBiasFieldAsImage(img)), sitk.sitkFloat32)

def register_and_strip(img):
    tpl, mask = _get_mni()
    tx = sitk.CenteredTransformInitializer(tpl, img, sitk.AffineTransform(3),
                                           sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50); reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.1)
    reg.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 200)
    reg.SetInterpolator(sitk.sitkLinear); reg.SetInitialTransform(tx, inPlace=False)
    try: tx = reg.Execute(tpl, img)
    except Exception: pass
    out = sitk.Resample(img, tpl, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    out = sitk.Mask(out, sitk.Cast(mask, sitk.sitkUInt8))   # skull-strip
    return out

def to_canonical_array(img):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "v.nii.gz"); sitk.WriteImage(img, p)
        return np.squeeze(np.asarray(nib.as_closest_canonical(nib.load(p)).get_fdata(), dtype=np.float32))

def normalise(v):
    m = v > np.percentile(v, 10); mu, sd = v[m].mean(), v[m].std()+1e-6
    return (v - mu) / sd

def to_uint8(sl):
    lo, hi = np.percentile(sl, (1,99)); s = np.clip(sl, lo, hi)
    return ((s-lo)/(hi-lo+1e-6)*255).astype(np.uint8)

def coronal_slices(vol):
    n = vol.shape[PLANE_AXIS]; out=[]
    for f in SLICE_FRACS:
        i = int(round(f*(n-1))); out.append(np.take(vol, i, axis=PLANE_AXIS))
    return out

def subject_splits(items):
    by = defaultdict(list)
    for s,l in items: by[l].append(s)
    a={}; tr,va,te = SPLIT_RATIOS
    for l,subs in by.items():
        subs=sorted(set(subs)); random.Random(SEED).shuffle(subs); n=len(subs)
        ntr,nva=round(tr*n),round(va*n)
        for i,s in enumerate(subs):
            a[s]="train" if i<ntr else "val" if i<ntr+nva else "test"
    return a

def load_any(path):
    if path.lower().endswith((".dcm",)) or os.path.isdir(path):
        r=sitk.ImageSeriesReader(); ids=r.GetGDCMSeriesIDs(path)
        files=r.GetGDCMSeriesFileNames(path, ids[0]) if ids else sorted(glob.glob(os.path.join(path,"*.dcm")))
        r.SetFileNames(files); return r.Execute()
    return sitk.ReadImage(path, sitk.sitkFloat32)

def gather(args):
    rows=[]  # (subject_id, label, path)
    if args.labels:
        with open(args.labels, newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r["subject_id"], r["label"], r["path"]))
    else:
        for lab in ("CN","MCI","AD"):
            for ext in ("*.nii","*.nii.gz","*.img"):
                for p in glob.glob(os.path.join(args.src, lab, ext)):
                    sid=os.path.splitext(os.path.basename(p))[0].replace(".nii","")
                    rows.append((sid, lab, p))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="root with <CN|MCI|AD>/<subject> volumes")
    ap.add_argument("--labels", default="", help="CSV: subject_id,label,path")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_register", action="store_true", help="skip MNI register+skull-strip (N4 only)")
    a=ap.parse_args()
    rows=gather(a)
    if not rows: raise SystemExit("No inputs found - check --src layout or --labels CSV.")
    splits=subject_splits([(s,l) for s,l,_ in rows])
    vdir=os.path.join(a.out, a.cohort, "volumes"); os.makedirs(vdir, exist_ok=True)
    done=0
    for sid,lab,src in rows:
        try:
            img=n4(load_any(src))
            if not a.no_register: img=register_and_strip(img)
            arr=to_canonical_array(img)
            sp=splits[sid]; cls=os.path.join(a.out,a.cohort,"slices",sp,lab); os.makedirs(cls, exist_ok=True)
            for i,sl in enumerate(coronal_slices(arr)):
                Image.fromarray(to_uint8(sl)).convert("L").resize((IMG_SIZE,IMG_SIZE),Image.BILINEAR)\
                     .save(os.path.join(cls, f"{sid}_s{i}.png"))
            nv=normalise(arr); fac=[t/s for t,s in zip(VOL_SHAPE_3D, nv.shape)]
            nib.save(nib.Nifti1Image(zoom(nv,fac,order=1).astype(np.float32), np.eye(4)),
                     os.path.join(vdir, f"{sid}.nii.gz"))
            done+=1
            if done%10==0: print(f"  {done}/{len(rows)} cleaned")
        except Exception as e:
            print(f"  !! {sid} failed: {e}")
    print(f"\nDONE: {done}/{len(rows)} subjects -> {os.path.join(a.out,a.cohort)}")
    print("Next: extract_planes.py on this folder, then the retrain notebook.")

if __name__ == "__main__":
    main()
