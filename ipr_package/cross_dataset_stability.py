"""
cross_dataset_stability.py — compare SHAP top-k rankings between
two datasets trained on the SAME common feature space.

Reads the two stability_rankings.csv files produced by running stability.py
on uci2015_common.csv and tan2018_common.csv, and builds a 20x20 cross-dataset
Jaccard-similarity matrix of top-k feature sets: UCI (model, seed) rows vs
Tan (model, seed) columns.

Usage (from the ipr_package/ folder):
    python cross_dataset_stability.py \
        --uci-rankings ../results/uci_common/stability_rankings.csv \
        --tan-rankings ../results/tan_common/stability_rankings.csv \
        --out ../results/cross_dataset

Outputs in --out:
    cross_dataset_heatmap.png      20x20 cross-dataset Jaccard heatmap
    cross_dataset_summary.json     diagonal, within-model, overall means
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS_ORDERED = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost"]
SEEDS = [42, 7, 123, 2026, 999]
MODEL_ABBR = {
    "LogisticRegression": "Lo",
    "DecisionTree":       "De",
    "RandomForest":       "Ra",
    "XGBoost":            "XG",
}


def load_top_k(rankings_csv, k=5):
    """Return dict (model, seed) -> set of top-k feature names."""
    df = pd.read_csv(rankings_csv)
    out = {}
    for (model, seed), group in df.groupby(["model", "seed"]):
        top = group.sort_values("rank").head(k)["feature"].tolist()
        out[(model, seed)] = set(top)
    return out


def jaccard(a, b):
    if not (a | b):
        return 1.0
    return len(a & b) / len(a | b)


def cross_matrix(uci_top, tan_top):
    """Build 20x20 cross-dataset similarity matrix.
    Rows: UCI (model, seed) in MODELS_ORDERED x SEEDS order.
    Cols: Tan (model, seed) in the same order."""
    row_keys = [(m, s) for m in MODELS_ORDERED for s in SEEDS]
    col_keys = row_keys  # same structure for both datasets
    n = len(row_keys)
    M = np.zeros((n, n))
    for i, rkey in enumerate(row_keys):
        for j, ckey in enumerate(col_keys):
            if rkey in uci_top and ckey in tan_top:
                M[i, j] = jaccard(uci_top[rkey], tan_top[ckey])
            else:
                M[i, j] = np.nan
    return M, row_keys, col_keys


def plot_heatmap(M, row_keys, col_keys, title, out_path, topk):
    labels_row = [f"UCI-{MODEL_ABBR[m]}-s{s}" for m, s in row_keys]
    labels_col = [f"Tan-{MODEL_ABBR[m]}-s{s}" for m, s in col_keys]
    n = len(row_keys)
    fig_w = 0.65 * n + 4
    fig_h = 0.55 * n + 2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels_col, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels_row, fontsize=9)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                color = "white" if M[i, j] < 0.5 else "black"
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        color=color, fontsize=7)
    # Model-group dividers
    row_models = [k[0] for k in row_keys]
    col_models = [k[0] for k in col_keys]
    for i in range(1, n):
        if row_models[i] != row_models[i-1]:
            ax.axhline(i - 0.5, color="red", linewidth=2)
        if col_models[i] != col_models[i-1]:
            ax.axvline(i - 0.5, color="red", linewidth=2)
    ax.set_title(title, fontsize=12, pad=10)
    plt.colorbar(im, ax=ax,
                 label=f"Jaccard similarity of top-{topk} features (UCI vs Tan)",
                 shrink=0.8)
    ax.set_xlabel("Tan 2018 (model, seed)", fontsize=11, labelpad=8)
    ax.set_ylabel("UCI 2015 (model, seed)", fontsize=11, labelpad=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def summarise(M, row_keys, col_keys):
    """Summarise the cross-dataset matrix."""
    # Diagonal = same (model, seed) across datasets.
    diag_vals = [M[i, i] for i in range(len(row_keys))
                 if not np.isnan(M[i, i])]

    # Same-model block means (e.g. UCI-LR-*, Tan-LR-*)
    same_model = {}
    for m in MODELS_ORDERED:
        vals = [M[i, j] for i, rk in enumerate(row_keys)
                for j, ck in enumerate(col_keys)
                if rk[0] == m and ck[0] == m and not np.isnan(M[i, j])]
        same_model[m] = float(np.mean(vals)) if vals else None

    # Same (model, seed) across datasets (diagonal)
    same_model_same_seed = {}
    for m in MODELS_ORDERED:
        vals = [M[i, j] for i, rk in enumerate(row_keys)
                for j, ck in enumerate(col_keys)
                if rk == ck and rk[0] == m and not np.isnan(M[i, j])]
        same_model_same_seed[m] = float(np.mean(vals)) if vals else None

    # Different model across datasets
    diff_model = [M[i, j] for i, rk in enumerate(row_keys)
                  for j, ck in enumerate(col_keys)
                  if rk[0] != ck[0] and not np.isnan(M[i, j])]

    all_vals = [v for v in M.flatten() if not np.isnan(v)]
    return {
        "overall_mean":            float(np.mean(all_vals)) if all_vals else None,
        "overall_min":             float(np.min(all_vals)) if all_vals else None,
        "overall_max":             float(np.max(all_vals)) if all_vals else None,
        "diagonal_mean":           float(np.mean(diag_vals)) if diag_vals else None,
        "same_model_mean":         same_model,
        "same_model_same_seed_mean": same_model_same_seed,
        "different_model_mean":    float(np.mean(diff_model)) if diff_model else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uci-rankings", required=True)
    p.add_argument("--tan-rankings", required=True)
    p.add_argument("--out", default="../results/cross_dataset")
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Loading UCI rankings: {args.uci_rankings}")
    uci_top = load_top_k(args.uci_rankings, k=args.topk)
    print(f"      {len(uci_top)} (model, seed) rankings loaded")

    print(f"[2/3] Loading Tan rankings: {args.tan_rankings}")
    tan_top = load_top_k(args.tan_rankings, k=args.topk)
    print(f"      {len(tan_top)} (model, seed) rankings loaded")

    print(f"[3/3] Building cross-dataset matrix and plotting")
    M, row_keys, col_keys = cross_matrix(uci_top, tan_top)
    heatmap_path = out / "cross_dataset_heatmap.png"
    title = (f"Cross-dataset SHAP top-{args.topk} stability "
             f"— UCI 2015 vs Tan 2018 (common features)")
    plot_heatmap(M, row_keys, col_keys, title, heatmap_path, args.topk)
    print(f"      -> {heatmap_path}")

    summary = summarise(M, row_keys, col_keys)
    summary_path = out / "cross_dataset_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"      -> {summary_path}")

    print(f"\n      Cross-dataset Summary:")
    print(f"        Overall mean Jaccard:        {summary['overall_mean']:.3f}")
    print(f"        Min / Max:                   {summary['overall_min']:.3f}"
          f" / {summary['overall_max']:.3f}")
    print(f"        Diagonal mean (same model + seed, both datasets): "
          f"{summary['diagonal_mean']:.3f}")
    print(f"        Same-model, same-seed by model:")
    for m, v in summary["same_model_same_seed_mean"].items():
        print(f"          {m:20s} {v:.3f}")
    print(f"        Same-model (any seeds, both datasets):")
    for m, v in summary["same_model_mean"].items():
        print(f"          {m:20s} {v:.3f}")
    print(f"        Different-model (cross-family, both datasets): "
          f"{summary['different_model_mean']:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
