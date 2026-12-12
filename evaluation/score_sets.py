"""
Send labelled test sets to the running server and keep every probability.

    python score_sets.py --mode mambad --set adni_test=data/adni --set oasis1=data/oasis1
    python score_sets.py --mode mambad --set oasis1=data/oasis1 --rotate

Each folder holds CN/, MCI/ and AD/ sub-folders. Start the server first, with
AD_MAMBAD_ONLY=1 for --mode mambad. Output: results/<mode>_<set>_rot<0|90>.csv.
Needs Pillow; everything else is the standard library.
"""
import argparse
import csv
import io
import os
import tempfile
import time

from PIL import Image

import batch_eval

LABELS = ["CN", "MCI", "AD"]


def rotated_copy(path, folder):
    """90 degrees clockwise, saved under the same stem."""
    name = os.path.splitext(os.path.basename(path))[0] + ".png"
    out = os.path.join(folder, name)
    Image.open(path).transpose(Image.ROTATE_270).save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:5000")
    ap.add_argument("--mode", required=True, choices=["mambad", "ensemble"])
    ap.add_argument("--set", action="append", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--rotate", action="store_true", help="rotate images by 90 degrees")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for item in args.set:
        name, folder = item.split("=", 1)
        items, _ = batch_eval.gather_from_dir(folder, LABELS, split="")
        if args.limit:
            items = items[:args.limit]
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for path, true in items:
                send = rotated_copy(path, tmp) if args.rotate else path
                start = time.perf_counter()
                r = batch_eval.post_image(args.server, send, 120)
                ms = (time.perf_counter() - start) * 1000
                p = r["probabilities"]
                rows.append(dict(
                    file=os.path.basename(path), true=true, pred=r["stage"],
                    confidence=r["confidence"], margin=r["margin"],
                    p_CN=p["CN"], p_MCI=p["MCI"], p_AD=p["AD"],
                    uncertain=int(r["uncertain"]), view=r["view"],
                    view_method=r["view_method"],
                    view_mismatch=int(r["view_mismatch"]),
                    was_cleaned=int(r["was_cleaned"]), ms=round(ms, 1)))
        out = os.path.join(args.out_dir,
                           f"{args.mode}_{name}_rot{90 if args.rotate else 0}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(out, len(rows), "images")


if __name__ == "__main__":
    main()
