"""
stability.py — SHAP explanation stability analysis.

Re-trains Logistic Regression and Random Forest across 5 seeds,
computes SHAP values for each (10 runs total), and produces a
Jaccard-similarity heatmap of top-k feature rankings across all
(model, seed) pairs.

Usage (from the ipr_package/ folder):
    python stability.py --data ../data/raw/uci2015/uci2015_phishing.csv \\
                        --out ../results

Add --dedupe to repeat the whole analysis on the deduplicated dataset:
    python stability.py --data ../data/raw/uci2015/uci2015_phishing.csv \\
                        --out ../results --dedupe

Outputs in --out:
    stability_rankings.csv       top-10 SHAP features per model per seed
    stability_heatmap.png        Jaccard heatmap across all 10 runs
    stability_heatmap_dedup.png  (same but on deduplicated data, if --dedupe)
    stability_summary.json       mean/min/max Jaccard + within- vs across-model
"""
import argparse, json, warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import shap

warnings.filterwarnings("ignore")

SEEDS = [42, 7, 123, 2026, 999]
SAMPLE_SIZE = 500  # SHAP subsample size for speed


def train_and_shap(df, model_name, seed):
    """Train one model with one seed, return features ranked by mean |SHAP|."""
    X = df.drop(columns="Result")
    y = df["Result"].map({-1: 1, 1: 0}).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=seed)

    sample = X_te.sample(min(SAMPLE_SIZE, len(X_te)), random_state=seed)

    if model_name == "LogisticRegression":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        model.fit(X_tr, y_tr)
        sample_scaled = model.named_steps["scale"].transform(sample)
        explainer = shap.LinearExplainer(model.named_steps["clf"], sample_scaled)
        sv = explainer.shap_values(sample_scaled)
    elif model_name == "RandomForest":
        model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        model.fit(X_tr, y_tr)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(sample)
        if isinstance(sv, list):
            sv = sv[1]
        elif hasattr(sv, "ndim") and sv.ndim == 3:
            sv = sv[..., 1]
    else:
        raise ValueError(f"Unknown model: {model_name}")

    mean_abs = np.abs(sv).mean(axis=0)
    ranked = pd.Series(mean_abs, index=X.columns).sort_values(ascending=False)
    return list(ranked.index), ranked.to_dict()


def jaccard_topk(a, b, k=5):
    sa, sb = set(a[:k]), set(b[:k])
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0


def pairwise_jaccard_matrix(rankings, k=5):
    keys = list(rankings.keys())
    n = len(keys)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = jaccard_topk(rankings[keys[i]], rankings[keys[j]], k=k)
    return M, keys


def plot_heatmap(M, keys, title, out_path, topk):
    """Plot the Jaccard similarity heatmap with model-group boundaries."""
    labels = [f"{m[:2]}-s{s}" for m, s in keys]
    n = len(keys)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2, 1.0 * n + 1.5))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    for i in range(n):
        for j in range(n):
            color = "white" if M[i, j] < 0.5 else "black"
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                    color=color, fontsize=8)
    # Group dividers (between models)
    model_names = [k[0] for k in keys]
    for i in range(1, n):
        if model_names[i] != model_names[i-1]:
            ax.axhline(i - 0.5, color="red", linewidth=2)
            ax.axvline(i - 0.5, color="red", linewidth=2)
    ax.set_title(title, fontsize=12, pad=10)
    plt.colorbar(im, ax=ax, label=f"Jaccard similarity of top-{topk} features",
                 shrink=0.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def summarise(M, keys):
    mask = ~np.eye(len(keys), dtype=bool)
    off_diag = M[mask]
    models = sorted(set(k[0] for k in keys))
    within = {}
    for m in models:
        vals = [M[i, j] for i in range(len(keys)) for j in range(len(keys))
                if i != j and keys[i][0] == m and keys[j][0] == m]
        within[m] = float(np.mean(vals)) if vals else None
    across = [M[i, j] for i in range(len(keys)) for j in range(len(keys))
              if i != j and keys[i][0] != keys[j][0]]
    return {
        "mean_off_diagonal": float(off_diag.mean()),
        "min_off_diagonal":  float(off_diag.min()),
        "max_off_diagonal":  float(off_diag.max()),
        "within_model_mean": within,
        "across_model_mean": float(np.mean(across)) if across else None,
    }


def run_once(df, out_dir, topk, label=""):
    print(f"[2/3]{label} Training and computing SHAP for 2 models x 5 seeds = 10 runs")
    rankings = {}
    shap_scores = {}
    for model_name in ["LogisticRegression", "RandomForest"]:
        for seed in SEEDS:
            print(f"      {model_name:20s} seed={seed:5d} ...", end="", flush=True)
            ranked, scores = train_and_shap(df, model_name, seed)
            rankings[(model_name, seed)] = ranked
            shap_scores[(model_name, seed)] = scores
            print(" done")

    rows = []
    for (model, seed), ranks in rankings.items():
        for rank_pos, feat in enumerate(ranks[:10], start=1):
            rows.append({
                "model": model, "seed": seed, "rank": rank_pos,
                "feature": feat,
                "mean_abs_shap": round(shap_scores[(model, seed)][feat], 4),
            })
    suffix = label.strip().replace(" ", "_").strip("()").lower()
    suffix = f"_{suffix}" if suffix else ""
    ranks_path = out_dir / f"stability_rankings{suffix}.csv"
    pd.DataFrame(rows).to_csv(ranks_path, index=False)
    print(f"      -> {ranks_path}")

    print(f"[3/3]{label} Computing pairwise Jaccard and plotting heatmap")
    M, keys = pairwise_jaccard_matrix(rankings, k=topk)
    heatmap_path = out_dir / f"stability_heatmap{suffix}.png"
    title_suffix = label.strip() if label else ""
    title = f"SHAP top-{topk} stability — Jaccard similarity{(' ' + title_suffix) if title_suffix else ''}"
    plot_heatmap(M, keys, title, heatmap_path, topk)
    print(f"      -> {heatmap_path}")

    summary = summarise(M, keys)
    summary["label"] = label.strip() or "default"
    summary["n_rows"] = int(len(df))
    print(f"\n      Summary{label}:")
    print(f"        Mean off-diagonal Jaccard:  {summary['mean_off_diagonal']:.3f}")
    print(f"        Min / Max:                  {summary['min_off_diagonal']:.3f} / {summary['max_off_diagonal']:.3f}")
    for m, v in summary["within_model_mean"].items():
        print(f"        Within-{m:20s} (across seeds): {v:.3f}")
    print(f"        Across-model (LR vs RF):     {summary['across_model_mean']:.3f}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--dedupe", action="store_true",
                   help="Also run on deduplicated data for the C-pivot comparison")
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Loading {args.data}")
    df = pd.read_csv(args.data)
    print(f"      shape: {df.shape}")
    summaries = []
    summaries.append(run_once(df, out, args.topk, label=""))

    if args.dedupe:
        print(f"\n[1/3] Repeating on deduplicated data")
        dup_before = len(df)
        df_dedup = df.drop_duplicates().reset_index(drop=True)
        print(f"      shape after dedup: {df_dedup.shape} "
              f"(removed {dup_before - len(df_dedup):,})")
        summaries.append(run_once(df_dedup, out, args.topk, label=" (deduped)"))

    with (out / "stability_summary.json").open("w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\n      -> {out / 'stability_summary.json'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
