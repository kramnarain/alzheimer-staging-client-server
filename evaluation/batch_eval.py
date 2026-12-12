"""
Score a folder of labelled slices through the running server and report metrics.

Every image goes to /predict over HTTP, so cleaning, plane detection, scoring and
the confidence gate are applied exactly as for a browser upload.

Layout: <root>/<CN|MCI|AD>/*, optionally below <root>/<split>/, or a CSV given by
--manifest with columns path,label.

    python batch_eval.py --data data/test_slices

Writes batch_eval_per_image.csv, batch_eval_summary.txt and .json.
Standard library only.
"""
import argparse
import csv
import json
import mimetypes
import os
import sys
import time
import urllib.request
import uuid

IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff")
DEFAULT_LABELS = ["CN", "MCI", "AD"]


# --------------------------------------------------------------------------
# collect (path, true_label) pairs
# --------------------------------------------------------------------------
def gather_from_dir(root, labels, split):
    base = root
    if split:
        cand = os.path.join(root, split)
        if os.path.isdir(cand):
            base = cand
    # auto-pick test/ if present and no explicit split asked
    elif os.path.isdir(os.path.join(root, "test")):
        base = os.path.join(root, "test")
    items = []
    for lab in labels:
        d = os.path.join(base, lab)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(IMG_EXTS):
                items.append((os.path.join(d, fn), lab))
    return items, base


def gather_from_manifest(path, labels):
    items = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        pcol = cols.get("path") or cols.get("file") or cols.get("filepath")
        lcol = cols.get("label") or cols.get("true") or cols.get("class")
        if not pcol or not lcol:
            sys.exit("Manifest needs 'path' and 'label' columns.")
        for row in reader:
            lab = (row[lcol] or "").strip()
            if lab in labels:
                items.append((row[pcol].strip(), lab))
    return items


# --------------------------------------------------------------------------
# HTTP multipart POST to /predict  (stdlib only)
# --------------------------------------------------------------------------
def post_image(server, img_path, timeout):
    with open(img_path, "rb") as fh:
        data = fh.read()
    boundary = "----adnbatch" + uuid.uuid4().hex
    ctype = mimetypes.guess_type(img_path)[0] or "application/octet-stream"
    fname = os.path.basename(img_path)
    pre = ("--%s\r\nContent-Disposition: form-data; name=\"image\"; "
           "filename=\"%s\"\r\nContent-Type: %s\r\n\r\n" % (boundary, fname, ctype))
    body = pre.encode("utf-8") + data + ("\r\n--%s--\r\n" % boundary).encode("utf-8")
    req = urllib.request.Request(
        server.rstrip("/") + "/predict", data=body,
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def build_report(rows, labels):
    """rows: list of dicts with true,pred,gated(bool)."""
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    # confusion counts predicted class; a gated item is counted as its own
    # predicted stage too (the server still has a top-1), but we also report
    # a gate-aware view where gated == abstain.
    cm = [[0] * n for _ in range(n)]
    cm_sel = [[0] * n for _ in range(n)]   # selective: gated excluded
    gated_total = 0
    for r in rows:
        if r["true"] not in idx or r["pred"] not in idx:
            continue
        cm[idx[r["true"]]][idx[r["pred"]]] += 1
        if r["gated"]:
            gated_total += 1
        else:
            cm_sel[idx[r["true"]]][idx[r["pred"]]] += 1

    def metrics(mat):
        total = sum(sum(row) for row in mat)
        correct = sum(mat[i][i] for i in range(n))
        acc = correct / total if total else 0.0
        per = {}
        recalls = []
        for i, lab in enumerate(labels):
            tp = mat[i][i]
            fn = sum(mat[i]) - tp
            fp = sum(mat[r][i] for r in range(n)) - tp
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            support = sum(mat[i])
            per[lab] = dict(precision=prec, recall=rec, f1=f1, support=support)
            if support:
                recalls.append(rec)
        bacc = sum(recalls) / len(recalls) if recalls else 0.0
        macro_f1 = sum(per[l]["f1"] for l in labels) / n
        return dict(total=total, correct=correct, accuracy=acc,
                    balanced_accuracy=bacc, macro_f1=macro_f1, per_class=per)

    overall = metrics(cm)            # gated counted as its top-1 guess
    selective = metrics(cm_sel)      # gated treated as abstain (excluded)
    return dict(labels=labels, confusion=cm, confusion_selective=cm_sel,
                gated_total=gated_total, overall=overall, selective=selective)


def fmt_summary(rep, meta):
    labels = rep["labels"]
    L = []
    L.append("Alzheimer's staging server - batch accuracy test")
    L.append("=" * 54)
    for k, v in meta.items():
        L.append(f"{k}: {v}")
    L.append("")
    L.append("Confusion matrix  (rows = true, cols = predicted top-1)")
    head = "true\\pred".ljust(10) + "".join(l.rjust(8) for l in labels) + "   total"
    L.append(head)
    for i, lab in enumerate(labels):
        row = rep["confusion"][i]
        L.append(lab.ljust(10) + "".join(str(c).rjust(8) for c in row)
                 + str(sum(row)).rjust(8))
    L.append("")

    def block(name, m):
        L.append(f"[{name}]  n={m['total']}  correct={m['correct']}")
        L.append(f"  accuracy           = {m['accuracy']*100:6.2f}%")
        L.append(f"  balanced accuracy  = {m['balanced_accuracy']*100:6.2f}%")
        L.append(f"  macro-F1           = {m['macro_f1']*100:6.2f}%")
        L.append(f"  {'class':<6}{'prec':>8}{'recall':>9}{'f1':>8}{'support':>9}")
        for lab in labels:
            p = m["per_class"][lab]
            L.append(f"  {lab:<6}{p['precision']*100:8.2f}{p['recall']*100:9.2f}"
                     f"{p['f1']*100:8.2f}{p['support']:9d}")
        L.append("")

    block("ALL images - gated counted as its top-1 label", rep["overall"])
    cov = (rep["overall"]["total"] - rep["gated_total"])
    cov_pct = 100.0 * cov / rep["overall"]["total"] if rep["overall"]["total"] else 0.0
    L.append(f"Gated as Uncertain (OOD/low-confidence): {rep['gated_total']} "
             f"of {rep['overall']['total']}  (coverage {cov_pct:.1f}%)")
    L.append("")
    block("CONFIDENT only - Uncertain items excluded (selective accuracy)",
          rep["selective"])
    return "\n".join(L)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Batch accuracy test against the AD staging server.")
    ap.add_argument("--server", default="http://127.0.0.1:5000", help="server base URL")
    ap.add_argument("--data", help="root folder (class sub-folders, or with train/val/test)")
    ap.add_argument("--split", default="", help="sub-split to use e.g. test / val (default: test if present)")
    ap.add_argument("--manifest", help="CSV with path,label (instead of --data)")
    ap.add_argument("--labels", nargs="+", default=DEFAULT_LABELS, help="class names in index order")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0, help="only test the first N images (0 = all)")
    args = ap.parse_args()

    if not args.data and not args.manifest:
        ap.error("give --data <folder> or --manifest <csv>")

    if args.manifest:
        items = gather_from_manifest(args.manifest, args.labels)
        base = args.manifest
    else:
        items, base = gather_from_dir(args.data, args.labels, args.split)
    if args.limit:
        items = items[:args.limit]
    if not items:
        sys.exit("No labelled images found. Check --data/--manifest and --labels.")

    # health check
    try:
        with urllib.request.urlopen(args.server.rstrip("/") + "/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        print(f"Server: mode={health.get('mode')}  model={health.get('model')}")
        print(f"  note: {health.get('note')}")
    except Exception as e:
        sys.exit(f"Could not reach the server at {args.server} (/health): {e}\n"
                 "Start the server first.")

    print(f"Testing {len(items)} images from: {base}\n")
    rows = []
    t0 = time.time()
    for i, (path, true) in enumerate(items, 1):
        try:
            res = post_image(args.server, path, args.timeout)
        except Exception as e:
            print(f"[{i}/{len(items)}] {os.path.basename(path)}  ERROR: {e}")
            rows.append(dict(path=path, true=true, pred="ERROR", confidence=0.0,
                             gated=True, uncertain=True, view="", view_mismatch="",
                             was_cleaned="", error=str(e)))
            continue
        if res.get("error"):
            rows.append(dict(path=path, true=true, pred="ERROR", confidence=0.0,
                             gated=True, uncertain=True, view="", view_mismatch="",
                             was_cleaned="", error=res["error"]))
            continue
        pred = res.get("stage", "")
        conf = float(res.get("confidence", 0.0))
        uncertain = bool(res.get("uncertain", False))
        vmis = bool(res.get("view_mismatch", False))
        gated = uncertain or vmis
        rows.append(dict(path=path, true=true, pred=pred, confidence=conf,
                         gated=gated, uncertain=uncertain,
                         view=res.get("view", ""), view_mismatch=vmis,
                         was_cleaned=res.get("was_cleaned", ""), error=""))
        mark = "OK " if pred == true else "xx "
        flag = " [gated]" if gated else ""
        if i % 10 == 0 or i == len(items):
            print(f"[{i}/{len(items)}] {mark}{os.path.basename(path)[:34]:34} "
                  f"true={true:<3} pred={pred:<3} conf={conf*100:4.0f}%{flag}")

    elapsed = time.time() - t0
    rep = build_report(rows, args.labels)
    meta = {
        "server": args.server,
        "source": base,
        "images_tested": len(rows),
        "labels": " ".join(args.labels),
        "server_model": health.get("model"),
        "server_note": health.get("note"),
        "elapsed_sec": round(elapsed, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    per_csv = os.path.join(args.out_dir, "batch_eval_per_image.csv")
    with open(per_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "true", "pred", "correct",
                                          "confidence", "gated", "uncertain",
                                          "view", "view_mismatch", "was_cleaned", "error"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "correct": int(r["pred"] == r["true"])})

    summ = fmt_summary(rep, meta)
    with open(os.path.join(args.out_dir, "batch_eval_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summ + "\n")
    with open(os.path.join(args.out_dir, "batch_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "report": rep}, f, indent=2)

    print("\n" + summ)
    print(f"\nPer-image CSV : {per_csv}")
    print(f"Summary       : {os.path.join(args.out_dir, 'batch_eval_summary.txt')}")


if __name__ == "__main__":
    main()
