# ipr_package

Core pipeline for the comparative study of ensemble meta-learners on content-and-host phishing detection.

## Scripts

- `pipeline.py` — exploratory data analysis, baseline training (Logistic Regression and Random Forest) across five random seeds with mean ± standard deviation reporting, and global SHAP summary generation for the best-seed Random Forest.
- `build_ipr.py` — assembles a progress-report `.docx` from pipeline outputs, with real metrics and figures embedded.

## Usage

### 1. Run the pipeline

    python pipeline.py --data ../data/raw/uci2015/uci2015_phishing.csv --out ../results

Produces, in `../results/`:

- `figures/01_class_balance.png` — dataset class distribution
- `figures/02_feature_target_corr.png` — univariate feature-target correlations
- `figures/03_shap_summary_rf.png` — global SHAP beeswarm for Random Forest
- `metrics.json` — all numerical results in one file
- `seed_results.csv` — per-seed metrics for each model

### 2. Build the progress report

    python build_ipr.py --results ../results --student "STUDENT_NUMBER" --name "FULL_NAME" --supervisor "SUPERVISOR_NAME" --out "STUDENT_NUMBER-FULL_NAME-report.docx"

## Dependencies

See `../requirements.txt` at the project root.
