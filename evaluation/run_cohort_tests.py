"""
Run batch_eval over several labelled test sets and write a combined summary.

    python run_cohort_tests.py --set oasis1=data/oasis1 --set oasis3=data/oasis3

Start the server first. Standard library only.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import batch_eval as be   # same folder

LABELS = ["CN", "MCI", "AD"]


def run_one(server, name, root, out_dir, timeout, limit, health):
    items, base = be.gather_from_dir(root, LABELS, split="test")
    if limit:
        items = items[:limit]
    if not items:
        print(f"  !! {name}: no labelled images under {root} - skipped")
        return None
    print(f"\n=== {name} : {len(items)} images ===\n  {base}")
    rows = []
    t0 = time.time()
    for i, (path, true) in enumerate(items, 1):
        try:
            res = be.post_image(server, path, timeout)
            if res.get("error"):
                raise RuntimeError(res["error"])
            pred = res.get("stage", "")
            conf = float(res.get("confidence", 0.0))
            uncertain = bool(res.get("uncertain", False))
            vmis = bool(res.get("view_mismatch", False))
            rows.append(dict(path=path, true=true, pred=pred, confidence=conf,
                             gated=uncertain or vmis, uncertain=uncertain,
                             view=res.get("view", ""), view_mismatch=vmis,
                             was_cleaned=res.get("was_cleaned", ""), error=""))
        except Exception as e:
            rows.append(dict(path=path, true=true, pred="ERROR", confidence=0.0,
                             gated=True, uncertain=True, view="", view_mismatch="",
                             was_cleaned="", error=str(e)))
        if i % 25 == 0 or i == len(items):
            acc = sum(1 for r in rows if r["pred"] == r["true"]) / len(rows)
            print(f"  [{i}/{len(items)}] running accuracy {acc*100:5.1f}%")
    elapsed = time.time() - t0

    rep = be.build_report(rows, LABELS)
    meta = {"dataset": name, "server": server, "source": base,
            "images_tested": len(rows), "labels": " ".join(LABELS),
            "server_model": health.get("model"), "server_note": health.get("note"),
            "elapsed_sec": round(elapsed, 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    import csv
    with open(os.path.join(out_dir, f"{name}_per_image.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "true", "pred", "correct",
                                          "confidence", "gated", "uncertain",
                                          "view", "view_mismatch", "was_cleaned", "error"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "correct": int(r["pred"] == r["true"])})
    summ = be.fmt_summary(rep, meta)
    with open(os.path.join(out_dir, f"{name}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summ + "\n")
    print(summ)
    return {"meta": meta, "report": rep}


def main():
    ap = argparse.ArgumentParser(description="Run the server accuracy test over several test sets.")
    ap.add_argument("--server", default="http://127.0.0.1:5000")
    ap.add_argument("--set", action="append", required=True, metavar="NAME=FOLDER",
                    help="a labelled test set; repeat for several")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0, help="first N images per dataset (0 = all)")
    args = ap.parse_args()

    datasets = [tuple(item.split("=", 1)) for item in args.set]

    # health check once
    try:
        with urllib.request.urlopen(args.server.rstrip("/") + "/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        sys.exit(f"Could not reach the server at {args.server}: {e}")
    print(f"Server: mode={health.get('mode')}  model={health.get('model')}")
    print(f"  note: {health.get('note')}")

    os.makedirs(args.out_dir, exist_ok=True)
    results = {}
    for name, root in datasets:
        res = run_one(args.server, name, root, args.out_dir,
                      args.timeout, args.limit, health)
        if res:
            results[name] = res

    # combined summary
    lines = ["Server accuracy - all test sets",
             "=" * 52,
             f"server model : {health.get('model')}",
             f"server note  : {health.get('note')}",
             f"run at       : {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    header = f"{'dataset':<14}{'n':>6}{'acc%':>9}{'bal.acc%':>10}{'macroF1%':>10}{'gated':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    for name, res in results.items():
        ov = res["report"]["overall"]
        lines.append(f"{name:<14}{ov['total']:>6}{ov['accuracy']*100:>9.2f}"
                     f"{ov['balanced_accuracy']*100:>10.2f}{ov['macro_f1']*100:>10.2f}"
                     f"{res['report']['gated_total']:>8}")
    lines.append("")
    lines.append("(acc counts each gated item as its top-1 label; per-dataset "
                 "files also report confident-only selective accuracy.)")
    combined = "\n".join(lines)
    with open(os.path.join(args.out_dir, "all_sets_summary.txt"), "w", encoding="utf-8") as f:
        f.write(combined + "\n")
    with open(os.path.join(args.out_dir, "all_sets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + combined)
    print(f"\nAll outputs in: {args.out_dir}")


if __name__ == "__main__":
    main()
