# House Price Prediction — Ames Housing Dataset

Regression project on the [Ames, Iowa housing dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) (1,460 training homes, 79 features). The goal is to predict `SalePrice` using proper preprocessing, cross-validation, and model comparison—not just fitting a tree on a handful of columns.

## Problem setup

House prices are **right-skewed**, so I model `log1p(SalePrice)` and report error on the log scale (comparable to **RMSLE**, the Kaggle metric). That keeps large expensive homes from dominating the loss.

Before modelling, I:

- Removed two known outliers (`GrLivArea > 4000` and `SalePrice < 200000`)
- Engineered features such as `TotalSF`, `HouseAge`, `RemodAge`, and `TotalBath`
- Treated missing values in columns like `PoolQC` and `Alley` as **“feature absent”** (`None`), not random missing data

All of this lives in `src/feature_engineering.py` so training and inference stay aligned.

## Results summary (5-fold CV, log-scale RMSE)

### 1) Baseline engineered pipeline (`reports/cv_results.csv`)

| Model | CV RMSE | Std |
|-------|---------|-----|
| Ridge | 0.1143 | 0.0083 |
| **Lasso** | **0.1135** | **0.0073** |
| Random Forest | 0.1360 | 0.0067 |
| Gradient Boosting | 0.1236 | 0.0074 |
| XGBoost | 0.1226 | 0.0058 |
| XGBoost (tuned) | 0.1177 | — |

### 2) Cleaned-data pipeline (`reports/cv_results_cleaned.csv`)

| Model | CV RMSE | Std |
|-------|---------|-----|
| Ridge | 0.1154 | 0.0075 |
| **Lasso** | **0.1141** | **0.0073** |
| Random Forest | 0.1356 | 0.0065 |
| Gradient Boosting | 0.1234 | 0.0067 |
| XGBoost | 0.1223 | 0.0051 |
| XGBoost (tuned) | 0.1175 | — |

### 3) SHAP-threshold feature selection sweep (`reports/cv_results_shap_threshold_sweep.csv`)

Thresholds tested: `0.001`, `0.005`, `0.01`, `0.015`, `0.02` (using cleaned data).

- First threshold where **XGBoost** beats **Lasso**: `0.015`
  - Lasso: `0.1462`
  - XGBoost: `0.1454`
- First threshold where **tuned XGBoost** beats **Lasso**: `0.010`
  - Lasso: `0.1232`
  - XGBoost (tuned): `0.1197`

Plot of all model curves:
- `reports/figures/model_rmse_vs_shap_threshold.png`

Lower is better.

## What I actually built

**Preprocessing (`src/preprocessing.py`)** — sklearn `Pipeline` + `ColumnTransformer`: median imputation + scaling for numerics, mode imputation + one-hot for categoricals. Wrapping this in the pipeline matters: during CV, imputers and scalers are fit **only on the training fold**, which avoids leakage from the validation set.

**Training (`src/train.py`)** — Compare Ridge, Lasso, Random Forest, Gradient Boosting, and XGBoost with 5-fold CV, then `GridSearchCV` on XGBoost (`model__*` hyperparameters because the estimator sits inside the pipeline). Supports `--cleaned`.

**Interpretability** — SHAP summary plots on the tuned tree model (`reports/figures/shap_*.png`) plus cleaned variants (`reports/figures/shap_*_cleaned.png`).

**SHAP feature-selection experiments** — Threshold sweep scripts to test whether filtering low-SHAP features changes model rankings:
- `scripts/run_shap_filtered_experiment.py`
- `scripts/run_shap_threshold_sweep.py`

**Inference (`src/predict.py`)** — Predict on test data, apply `expm1` to return dollars, write `submissions/submission_xgb_tuned.csv`.

## Project layout

```
House-Price-Prediction/
├── data/
│   ├── raw/              # train.csv, test.csv
│   └── processed/        # generated locally (gitignored)
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_interpretability.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── predict.py
├── reports/
│   ├── cv_results.csv
│   ├── cv_results_cleaned.csv
│   ├── cv_results_shap_threshold_sweep.csv
│   ├── shap_feature_importance_cleaned.csv
│   ├── shap_threshold_crossover_summary.csv
│   └── figures/
├── submissions/
├── scripts/              # helpers to regenerate plots
├── models/               # best_model.pkl (gitignored)
└── requirements.txt
```

## Setup and run

```bash
pip install -r requirements.txt

# Train + tune + save model and learning curve (baseline)
python -m src.train

# Train cleaned-data variant
python -m src.train --cleaned

# Regenerate EDA / SHAP figures
python scripts/generate_eda_figures.py
python scripts/generate_shap_figures.py
python scripts/generate_shap_figures.py --cleaned

# SHAP-threshold experiments
python scripts/run_shap_filtered_experiment.py
python scripts/run_shap_threshold_sweep.py

# Kaggle-style submission
python -m src.predict
```

Notebooks under `notebooks/` walk through EDA, feature engineering, training, and SHAP step by step.

## EDA takeaways

- **OverallQual** correlates most strongly with price (~0.79); **GrLivArea** is next (~0.71).
- **Neighborhood** separates price distributions clearly—location is a major driver.
- Log-transforming the target makes the distribution much easier to model.

## Requirements

- Python 3.10+
- See `requirements.txt` (pandas, scikit-learn, xgboost, shap, matplotlib, seaborn, jupyter, joblib)

## Notes from latest experiments

- Cleaning alone gave small gains to tree models, but did not make untuned XGBoost the global winner.
- SHAP-threshold filtering can make XGBoost outperform Lasso at stricter thresholds, but aggressive filtering also raises RMSE for all models.
- Around threshold `0.01` is a practical compromise for tuned XGBoost vs feature count in this project.
