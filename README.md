# tarun-phishing-content

**Explainable Content-and-Host Phishing Website Detection with Machine Learning**
A comparative study of ensemble meta-learners on public datasets.

7COM1086 Artificial Intelligence and Robotics Masters Project
University of Hertfordshire, 2026/27

## Overview

This project investigates how classical machine learning models and ensemble meta-learners (voting, stacking) compare on phishing-website detection when trained on HTML content and host-based features. Shapley Additive exPlanations (SHAP) are applied throughout so that every model's decisions can be inspected by a human analyst. The intended deployment context is a Security Operations Centre (SOC) triage pipeline, where accuracy must be paired with an explanation an analyst can defend.

## Research questions

1. Among classical ML models and ensemble meta-learners trained on HTML and host features, which family offers the best F1 score on UCI 2015 Phishing Websites?
2. How much do content and host features add in F1 over URL-only features, and is the added collection cost justified in a SOC-triage deployment?
3. Which features drive the predictions (SHAP), and do the top features agree across model families?
4. Does the UCI 2015 winner generalise to the Mendeley Phishing URL Dataset using a common feature subset (cross-dataset generalisation)?

## Datasets

- **UCI 2015 Phishing Websites** (Mohammad, Thabtah and McCluskey, 2015) — primary, ~11,055 instances, 30 pre-engineered features.
- **Mendeley Phishing URL Dataset** (Vrbancic, Fister and Podgorelec, 2020) — secondary, ~88,647 URLs, 111 features, used for cross-dataset evaluation.

Both datasets are gitignored. To reproduce: download `Training Dataset.arff` from [archive.ics.uci.edu/dataset/327/phishing+websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) and place it in `data/raw/uci2015/`.

## Quickstart

    pip install -r requirements.txt
    cd ipr_package
    python pipeline.py --data ../data/raw/uci2015/uci2015_phishing.csv --out ../results

## Repository layout

- `ipr_package/` — pipeline, EDA, baselines, SHAP, report builder
- `data/raw/uci2015/` — raw dataset (gitignored)
- `results/` — generated figures, metrics, per-seed results (gitignored)

## Reproducibility

- Five random seeds (42, 7, 123, 2026, 999) set in code before any stochastic operation.
- SHA-256 of raw dataset recorded under `checksums/`.
- Dependency versions pinned in `requirements.txt`.
- All transformers fitted on training data only.

## Author

Allashyam Tarun — University of Hertfordshire, 2026/27
