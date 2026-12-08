"""Summarize the sweep results into tables and charts for the report and README.

Reads every MOMENT result file in experiments/results/ (one JSON per model, data size and seed)
and the PCA baseline (pca_results.json). Writes to experiments/analysis/:

    summary.md                 tables for the report and README
    summary.csv                one row per model and data size
    recall_per_class.csv       mean recall for each class, model and data size
    macro_f1_vs_data.png       Chart 1: macro F1 vs training data size (tests the claim)
    detection_auc_vs_data.png  Chart 2: detection ROC-AUC vs training data size, with PCA
    confusion_<model>_<pct>pct.png   confusion matrices at the smallest and largest data size

Example:
    python experiments/analyze.py
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", default="experiments/results")
parser.add_argument("--pca", default="experiments/results/pca_results.json")
parser.add_argument("--out_dir", default="experiments/analysis")
args = parser.parse_args()

HARD_CLASSES = {0, 3, 9, 15}  # normal and the faults known to look like normal in TEP
MODELS = {
    "pretrained": {"label": "Pretrained MOMENT", "color": "#257de0", "marker": "o", "line": "-"},
    "scratch": {"label": "From-scratch MOMENT", "color": "#f47230", "marker": "s", "line": "--"},
}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)


# 1. Load runs

def per_class_f1(cm):
    """F1 for each class from a confusion matrix (rows = true class, columns = predicted)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return f1


runs = []
for path in sorted(Path(args.results_dir).glob("*pct_seed*.json")):
    r = json.load(open(path))
    if "model" not in r or "data_pct" not in r:
        continue
    run = {
        "model": r["model"],
        "pct": float(r["data_pct"]),
        "seed": r["seed"],
        "macro_f1": r["macro_f1"],
        "detection_auc": r["detection_auc"],
        "recall": [r["recall_per_class"][str(c)] for c in range(21)],
        "cm": r.get("confusion_matrix"),
    }
    if run["cm"] is not None:
        f1 = per_class_f1(run["cm"])
        keep = [c for c in range(21) if c not in HARD_CLASSES]
        run["macro_f1_excl"] = float(f1[keep].mean())
    runs.append(run)

if not runs:
    raise SystemExit(f"No result files found in {args.results_dir}")

groups = defaultdict(list)
for run in runs:
    groups[(run["model"], run["pct"])].append(run)
sizes = sorted({pct for _, pct in groups})
print(f"Loaded {len(runs)} runs: sizes {[f'{s:g}%' for s in sizes]}")


def stats(model, pct, key):
    vals = [r[key] for r in groups.get((model, pct), []) if r.get(key) is not None]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def fmt(s):
    return "n/a" if s is None else f"{s[0]:.3f} ± {s[1]:.3f} (n={s[2]})"


pca = json.load(open(args.pca)) if Path(args.pca).exists() else None


# 2. Tables

def comparison_table(key, title):
    lines = [f"### {title}", "",
             "| Training data | Pretrained MOMENT | From-scratch MOMENT | Difference | Larger than seed spread? |",
             "|---|---|---|---|---|"]
    for pct in sizes:
        p, s = stats("pretrained", pct, key), stats("scratch", pct, key)
        if p and s:
            diff = p[0] - s[0]
            spread = (p[1] ** 2 + s[1] ** 2) ** 0.5
            verdict = "yes" if abs(diff) > spread and min(p[2], s[2]) > 1 else "no"
            lines.append(f"| {pct:g}% | {fmt(p)} | {fmt(s)} | {diff:+.3f} | {verdict} |")
        else:
            lines.append(f"| {pct:g}% | {fmt(p)} | {fmt(s)} | n/a | n/a |")
    return lines


md = ["# Sweep results", "",
      "Values are the mean ± standard deviation over seeds. A difference counts as larger than the seed "
      "spread when it exceeds the combined standard deviation of the two models.", ""]
md += comparison_table("macro_f1", "Macro F1, all 21 classes (the claim)") + [""]
md += comparison_table("macro_f1_excl", "Macro F1 without classes 0, 3, 9 and 15") + [""]
md += comparison_table("detection_auc", "Detection ROC-AUC (normal vs any fault)")
if pca:
    md.append(f"\nPCA reference (no labeled faults needed): detection ROC-AUC {pca['detection_auc']:.3f}.")

recall_rows = ["model,data_pct," + ",".join(f"class_{c}" for c in range(21))]
for model in MODELS:
    for pct in sizes:
        rs = groups.get((model, pct))
        if rs:
            mean_recall = np.mean([r["recall"] for r in rs], axis=0)
            recall_rows.append(f"{model},{pct:g}," + ",".join(f"{v:.4f}" for v in mean_recall))
(out_dir / "recall_per_class.csv").write_text("\n".join(recall_rows) + "\n")

for pct in [sizes[0], sizes[-1]] if len(sizes) > 1 else sizes:
    md += ["", f"### Recall per class at {pct:g}% training data", "",
           "| Class | Pretrained | From scratch |", "|---|---|---|"]
    for c in range(21):
        vals = []
        for model in MODELS:
            rs = groups.get((model, pct))
            vals.append(f"{np.mean([r['recall'][c] for r in rs]):.2f}" if rs else "n/a")
        name = "0 (normal)" if c == 0 else str(c)
        md.append(f"| {name} | {vals[0]} | {vals[1]} |")

(out_dir / "summary.md").write_text("\n".join(md) + "\n")

csv = ["model,data_pct,n_seeds,macro_f1_mean,macro_f1_std,macro_f1_excl_mean,macro_f1_excl_std,detection_auc_mean,detection_auc_std"]
for model in MODELS:
    for pct in sizes:
        f, e, d = (stats(model, pct, k) for k in ("macro_f1", "macro_f1_excl", "detection_auc"))
        if f:
            e = e or (float("nan"), float("nan"), 0)
            csv.append(f"{model},{pct:g},{f[2]},{f[0]:.4f},{f[1]:.4f},{e[0]:.4f},{e[1]:.4f},{d[0]:.4f},{d[1]:.4f}")
(out_dir / "summary.csv").write_text("\n".join(csv) + "\n")


# 3. Charts

def style(ax, ylabel):
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s:g}%" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Share of training runs used", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)


def line_chart(key, ylabel, title, filename, pca_value=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    for model, spec in MODELS.items():
        pts = [(pct, stats(model, pct, key)) for pct in sizes]
        pts = [(pct, s) for pct, s in pts if s]
        if not pts:
            continue
        x = [p for p, _ in pts]
        y = np.array([s[0] for _, s in pts])
        sd = np.array([s[1] for _, s in pts])
        ax.fill_between(x, y - sd, y + sd, color=spec["color"], alpha=0.12, linewidth=0)
        ax.plot(x, y, spec["line"], color=spec["color"], linewidth=2, marker=spec["marker"],
                markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=spec["label"])
    if pca_value is not None:
        ax.axhline(pca_value, color=INK_2, linewidth=1.5, linestyle=":", label="PCA (no labeled faults needed)")
    style(ax, ylabel)
    ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 1.3)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=28)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8.5,
              labelcolor=INK, handlelength=2.5, borderaxespad=0.2)
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: ± 1 standard deviation.", color=INK_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / filename)
    plt.close(fig)


line_chart("macro_f1", "Macro F1 (21 classes)", "Macro F1 vs training data size", "macro_f1_vs_data.png")
line_chart("detection_auc", "Detection ROC-AUC", "Detection ROC-AUC vs training data size",
           "detection_auc_vs_data.png", pca["detection_auc"] if pca else None)


def confusion_chart(model, pct):
    cms = [r["cm"] for r in groups.get((model, pct), []) if r["cm"] is not None]
    if not cms:
        return
    cm = np.sum(cms, axis=0).astype(float)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6.2), dpi=200)
    im = ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(21))
    ax.set_yticks(range(21))
    ax.tick_params(labelsize=7, colors=INK_2, length=0)
    ax.set_xlabel("Predicted class", color=INK_2)
    ax.set_ylabel("True class", color=INK_2)
    for i in range(21):
        for j in range(21):
            if cm[i, j] >= 0.1:
                ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i, j] > 0.55 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{MODELS[model]['label']}, {pct:g}% training data (share of each true class)",
                 loc="left", color=INK, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7, colors=INK_2, length=0)
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_{model}_{pct:g}pct.png")
    plt.close(fig)


for pct in sorted({sizes[0], sizes[-1]}):
    for model in MODELS:
        confusion_chart(model, pct)

print((out_dir / "summary.md").read_text())
print(f"Saved tables and charts to {out_dir}/")