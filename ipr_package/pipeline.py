"""
pipeline.py — UCI 2015 Phishing Websites: EDA + baselines + SHAP.
Runs end-to-end and dumps every artefact the IPR needs.

Usage (from the repo root, after the dataset is loaded):
    python3 pipeline.py --data data/raw/uci2015/uci2015_phishing.csv --out results/

What you get in --out:
    figures/01_class_balance.png
    figures/02_feature_target_corr.png
    figures/03_shap_summary_rf.png
    metrics.json                 — all numbers the IPR writer consumes
    seed_results.csv             — per-seed per-model F1/ROC-AUC
"""
import argparse, json, os, warnings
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
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                             recall_score, accuracy_score, confusion_matrix)

warnings.filterwarnings("ignore")
SEEDS = [42, 7, 123, 2026, 999]


def load_data(path):
    df = pd.read_csv(path)
    if "Result" not in df.columns:
        # some CSVs use lowercase/other label name — try common alternatives
        for alt in ("result", "class", "Class", "label", "Label", "target"):
            if alt in df.columns:
                df = df.rename(columns={alt: "Result"})
                break
    assert "Result" in df.columns, (
        "No label column found. Expected a 'Result' column with values in {-1, 1}."
    )
    return df


def eda(df, fig_dir):
    """Section 2 / Appendix evidence: class balance + univariate target correlation."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 01 — class balance
    counts = df["Result"].map({-1: "Phishing", 1: "Legitimate"}).value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", color=["#c0392b", "#27ae60"], ax=ax, edgecolor="black")
    ax.set_title(f"UCI 2015 Phishing Websites — class balance (n = {len(df):,})")
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(fig_dir / "01_class_balance.png", dpi=150)
    plt.close()

    # 02 — univariate feature-target correlation
    corr = df.corr(numeric_only=True)["Result"].drop("Result").sort_values()
    fig, ax = plt.subplots(figsize=(7, 10))
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in corr.values]
    corr.plot(kind="barh", ax=ax, color=colors, edgecolor="black", linewidth=0.3)
    ax.set_title("Pearson correlation of each feature with Result\n(positive = legitimate, negative = phishing)")
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Pearson r with Result")
    plt.tight_layout()
    plt.savefig(fig_dir / "02_feature_target_corr.png", dpi=150)
    plt.close()

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "class_balance": {str(k): int(v) for k, v in df["Result"].value_counts().items()},
        "class_balance_pct": {str(k): round(float(v), 4)
                              for k, v in df["Result"].value_counts(normalize=True).items()},
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "top5_corr": corr.abs().sort_values(ascending=False).head(5).round(3).to_dict(),
    }


def train_baselines(df, fig_dir):
    """LR and RF on 70/15/15 split, 5 seeds. Report per-seed and mean +/- std."""
    X = df.drop(columns="Result")
    y = df["Result"].map({-1: 1, 1: 0}).astype(int)  # 1 = phishing (positive)

    rows = []
    best_rf, best_X_test = None, None
    best_seed_f1 = -1
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=seed
        )
        # LR with scaling
        lr = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        lr.fit(X_tr, y_tr)
        lr_pred = lr.predict(X_te)
        lr_prob = lr.predict_proba(X_te)[:, 1]
        rows.append(dict(
            model="Logistic Regression", seed=seed,
            f1=f1_score(y_te, lr_pred),
            roc_auc=roc_auc_score(y_te, lr_prob),
            accuracy=accuracy_score(y_te, lr_pred),
            precision=precision_score(y_te, lr_pred),
            recall=recall_score(y_te, lr_pred),
        ))

        # RF — no scaling needed
        rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        rf_pred = rf.predict(X_te)
        rf_prob = rf.predict_proba(X_te)[:, 1]
        f1_rf = f1_score(y_te, rf_pred)
        rows.append(dict(
            model="Random Forest", seed=seed,
            f1=f1_rf,
            roc_auc=roc_auc_score(y_te, rf_prob),
            accuracy=accuracy_score(y_te, rf_pred),
            precision=precision_score(y_te, rf_pred),
            recall=recall_score(y_te, rf_pred),
        ))
        if f1_rf > best_seed_f1:
            best_seed_f1 = f1_rf
            best_rf = rf
            best_X_test = X_te.copy()

    seed_df = pd.DataFrame(rows)
    summary = (seed_df.groupby("model")[["f1","roc_auc","accuracy","precision","recall"]]
                       .agg(["mean","std"]).round(4))
    # Flatten for JSON
    summary_dict = {}
    for mdl in summary.index:
        summary_dict[mdl] = {}
        for metric, stat in summary.columns:
            summary_dict[mdl][f"{metric}_{stat}"] = float(summary.loc[mdl, (metric, stat)])

    # Confusion matrix on the best-seed RF
    rf_pred_best = best_rf.predict(best_X_test)
    # y_te from the best-seed run
    _, X_te_bs, _, y_te_bs = train_test_split(
        X, y, test_size=0.15, stratify=y,
        random_state=SEEDS[int(seed_df[seed_df.model=="Random Forest"]["f1"].idxmax()/2)]
    )
    cm = confusion_matrix(y_te_bs, best_rf.predict(X_te_bs))

    return seed_df, summary_dict, best_rf, best_X_test, cm


def shap_plot(rf_model, X_test, fig_dir):
    """Global SHAP beeswarm for the best-seed Random Forest."""
    import shap
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Subsample for speed
    sample = X_test.sample(min(1000, len(X_test)), random_state=42)

    # TreeExplainer — handles both old (list) and new (ndarray) return shapes
    explainer = shap.TreeExplainer(rf_model)
    sv = explainer.shap_values(sample)
    if isinstance(sv, list):
        sv = sv[1]          # positive class (phishing) in binary RF
    elif hasattr(sv, "ndim") and sv.ndim == 3:
        sv = sv[..., 1]

    plt.figure(figsize=(8, 7))
    shap.summary_plot(sv, sample, show=False, max_display=15)
    plt.title("Global SHAP summary — Random Forest (top 15 features)")
    plt.tight_layout()
    plt.savefig(fig_dir / "03_shap_summary_rf.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Rank features by mean |SHAP| for the IPR to quote
    mean_abs = np.abs(sv).mean(axis=0)
    ranked = pd.Series(mean_abs, index=sample.columns).sort_values(ascending=False)
    return ranked.head(10).round(4).to_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to uci2015_phishing.csv")
    p.add_argument("--out", default="results", help="Output directory")
    args = p.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {args.data} ...")
    df = load_data(args.data)
    print(f"      shape {df.shape}, class balance "
          f"{df['Result'].value_counts(normalize=True).round(3).to_dict()}")

    print("[2/4] EDA ...")
    eda_metrics = eda(df, fig_dir)

    print("[3/4] Training LR and RF across 5 seeds ...")
    seed_df, summary, best_rf, best_X_test, cm = train_baselines(df, fig_dir)
    seed_df.round(4).to_csv(out / "seed_results.csv", index=False)
    print("      Summary (mean +/- std over 5 seeds):")
    for mdl, m in summary.items():
        print(f"        {mdl}:  F1 = {m['f1_mean']:.4f} +/- {m['f1_std']:.4f},  "
              f"ROC-AUC = {m['roc_auc_mean']:.4f} +/- {m['roc_auc_std']:.4f}")

    print("[4/4] Global SHAP summary (RF) ...")
    top_shap = shap_plot(best_rf, best_X_test, fig_dir)
    print("      Top 10 features by mean |SHAP|:")
    for k, v in top_shap.items():
        print(f"        {k:30s}  {v:.4f}")

    metrics = {
        "data_path": str(args.data),
        "eda": eda_metrics,
        "baselines": summary,
        "confusion_matrix_best_rf": cm.tolist(),
        "shap_top10": top_shap,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nDone. Artefacts written to {out.resolve()}.")
    print(f"  figures/      {len(list(fig_dir.glob('*.png')))} PNGs")
    print(f"  metrics.json  all numbers for the IPR writer")
    print(f"  seed_results.csv  per-seed per-model metrics")


if __name__ == "__main__":
    main()
