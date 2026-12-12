"""
Result figures of the paper, from the files written by score_sets.py and metrics.py.

    python make_result_figures.py results
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
BLUE, ORANGE, GREEN, GREY, RED = "#2F5D8C", "#D9822B", "#3C8D5A", "#8A8F98", "#B23A3A"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------- quantitative figures ----------------
E = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = os.path.join(E, "figures")
M = json.load(open(os.path.join(E, "metrics.json")))
C = ["CN", "MCI", "AD"]
SETS = [("adni_test", "ADNI held-out"), ("oasis1", "OASIS-1"), ("oasis3_stripped", "OASIS-3 stripped"),
        ("oasis3_unstripped", "OASIS-3 unstripped"), ("kaggle", "Kaggle")]


def rows(mode, name, rot=0):
    return list(csv.DictReader(open(os.path.join(E, f"{mode}_{name}_rot{rot}.csv"))))


def confusion(mode, fname):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9))
    for ax, (key, title) in zip(axes, SETS):
        cm = np.array(M[f"{mode}_{key}_rot0"]["all"]["cm"], float)
        sup = cm.sum(1, keepdims=True)
        norm = np.divide(cm, sup, out=np.zeros_like(cm), where=sup > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                txt = f"{int(cm[i, j])}\n{norm[i, j]:.2f}" if sup[i, 0] else "none"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.2, color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks(range(3), C, fontsize=7); ax.set_yticks(range(3), C if ax is axes[0] else [""] * 3, fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("Predicted", fontsize=7)
    axes[0].set_ylabel("True", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, fname)


def per_class(mode, fname):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.2), sharey=True)
    for ax, (key, title) in zip(axes, SETS):
        a = M[f"{mode}_{key}_rot0"]["all"]
        x = np.arange(3); w = 0.26
        for k, (lab, name, col) in enumerate([("prec", "Precision", BLUE), ("rec", "Recall", ORANGE), ("f1", "F1", GREEN)]):
            ax.bar(x + (k - 1) * w, a[lab], w, label=name, color=col)
        ax.set_xticks(x, C, fontsize=7); ax.set_ylim(0, 1); ax.set_title(title, fontsize=7.5)
    axes[0].set_ylabel("Score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=0.5)
    save(fig, fname)


def confidence(mode, fname):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.1), sharey=True)
    bins = np.linspace(0.3, 1.0, 15)
    for ax, (key, title) in zip(axes, SETS):
        r = rows(mode, key)
        ok = [float(x["confidence"]) for x in r if x["true"] == x["pred"]]
        no = [float(x["confidence"]) for x in r if x["true"] != x["pred"]]
        for v, col, lab in [(ok, GREEN, "Correct"), (no, RED, "Incorrect")]:
            ax.hist(v, bins=bins, weights=np.ones(len(v)) / len(v), histtype="step", color=col, label=lab, lw=1.3)
        ax.axvline(0.45, color="black", ls="--", lw=0.9)
        ax.set_title(title, fontsize=7.5); ax.set_xlabel("Top-class probability", fontsize=6.8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Fraction of group")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.4)
    save(fig, fname)


def overall():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = np.arange(len(SETS)); w = 0.36
    for k, (mode, name, col) in enumerate([("mambad", "MambAD alone", BLUE), ("ensemble", "Ensemble", ORANGE)]):
        v = [M[f"{mode}_{s}_rot0"]["all"]["bacc"] for s, _ in SETS]
        lo = [v[i] - M[f"{mode}_{s}_rot0"]["ci"][0] for i, (s, _) in enumerate(SETS)]
        hi = [M[f"{mode}_{s}_rot0"]["ci"][1] - v[i] for i, (s, _) in enumerate(SETS)]
        ax.bar(x + (k - 0.5) * w, v, w, color=col, label=name, yerr=[lo, hi], capsize=3, error_kw={"lw": 0.9})
    for i, (s, _) in enumerate(SETS):
        chance = 0.5 if s == "oasis1" else 1 / 3
        ax.hlines(chance, i - 0.45, i + 0.45, colors="black", linestyles="--", lw=1)
    ax.set_xticks(x, [t.replace("OASIS-3 ", "OASIS-3\n").replace("ADNI ", "ADNI\n") for _, t in SETS]); ax.set_ylim(0, 0.75); ax.set_ylabel("Balanced accuracy")
    ax.plot([], [], "k--", lw=1, label="Chance level")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    save(fig, "fig_overall.png")


def risk_coverage():
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.1), sharey=True)
    for ax, (key, title) in zip(axes, SETS):
        for mode, name, col in [("mambad", "MambAD alone", BLUE), ("ensemble", "Ensemble", ORANGE)]:
            r = sorted(rows(mode, key), key=lambda z: -float(z["confidence"]))
            corr = np.cumsum([z["true"] == z["pred"] for z in r]) / np.arange(1, len(r) + 1)
            cov = np.arange(1, len(r) + 1) / len(r)
            keep = cov >= 0.1
            ax.plot(cov[keep], corr[keep], color=col, label=name, lw=1.2)
        ax.set_title(title, fontsize=7.5); ax.set_xlabel("Coverage", fontsize=7); ax.tick_params(labelsize=7); ax.set_ylim(0, 0.9)
    axes[0].set_ylabel("Accuracy of accepted")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_risk_coverage.png")


def views():
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    names = [t for _, t in SETS]
    bottom = np.zeros(len(SETS))
    for v, col in [("coronal", BLUE), ("axial", ORANGE), ("sagittal", GREY)]:
        vals = []
        for s, _ in SETS:
            r = rows("mambad", s)
            vals.append(sum(z["view"] == v for z in r) / len(r))
        ax.barh(names, vals, left=bottom, color=col, label=v.capitalize())
        for i, (val, b) in enumerate(zip(vals, bottom)):
            if val > 0.07:
                ax.text(b + val / 2, i, f"{val*100:.0f}%", ha="center", va="center", color="white", fontsize=7.5)
        bottom += vals
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Fraction of uploads assigned to each plane")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig_views.png")


def orientation():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    x = np.arange(len(SETS)); w = 0.38
    for ax, mode, title in zip(axes, ["mambad", "ensemble"], ["MambAD alone", "Ensemble"]):
        for k, (rot, lab, col) in enumerate([(0, "As uploaded", BLUE), (90, "Rotated 90° clockwise", ORANGE)]):
            v = [M.get(f"{mode}_{s}_rot{rot}", {"all": {"bacc": 0}})["all"]["bacc"] for s, _ in SETS]
            ax.bar(x + (k - 0.5) * w, v, w, color=col, label=lab)
        ax.set_xticks(x, ["ADNI", "OASIS-1", "O3 str.", "O3 unstr.", "Kaggle"], fontsize=7)
        ax.set_title(title, fontsize=8); ax.set_ylim(0, 0.7)
    axes[0].set_ylabel("Balanced accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig_orientation.png")



for mode in ("mambad", "ensemble"):
    confusion(mode, f"fig_cm_{mode}.png")
    per_class(mode, f"fig_pc_{mode}.png")
    confidence(mode, f"fig_conf_{mode}.png")
overall()
risk_coverage()
views()
orientation()
