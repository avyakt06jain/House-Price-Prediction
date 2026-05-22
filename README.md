# House Price Prediction — Ames Housing Dataset

Regression project on the [Ames, Iowa housing dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) (1,460 training homes, 79 features). The goal is to predict `SalePrice` using proper preprocessing, cross-validation, and model comparison—not just fitting a tree on a handful of columns.

## Problem setup

House prices are **right-skewed**, so I model `log1p(SalePrice)` and report error on the log scale (comparable to **RMSLE**, the Kaggle metric). That keeps large expensive homes from dominating the loss.

Before modelling, I:

- Removed two known outliers (`GrLivArea > 4000` and `SalePrice < 200000`)
- Engineered features such as `TotalSF`, `HouseAge`, `RemodAge`, and `TotalBath`
- Treated missing values in columns like `PoolQC` and `Alley` as **“feature absent”** (`None`), not random missing data

All of this lives in `src/feature_engineering.py` so training and inference stay aligned.

## Results (5-fold CV, log-scale RMSE)

| Model | CV RMSE | Std |
|-------|---------|-----|
| Ridge | 0.114 | 0.008 |
| **Lasso** | **0.114** | **0.007** |
| Random Forest | 0.136 | 0.007 |
| Gradient Boosting | 0.124 | 0.007 |
| XGBoost | 0.123 | 0.006 |
| XGBoost (tuned) | 0.118 | — |

Lower is better. On this pipeline, **Lasso** edged the tree models; tuned **XGBoost** is still saved for SHAP and submission generation. Re-run `python -m src.train` to refresh `reports/cv_results.csv`.

## What I actually built

**Preprocessing (`src/preprocessing.py`)** — sklearn `Pipeline` + `ColumnTransformer`: median imputation + scaling for numerics, mode imputation + one-hot for categoricals. Wrapping this in the pipeline matters: during CV, imputers and scalers are fit **only on the training fold**, which avoids leakage from the validation set.

**Training (`src/train.py`)** — Compare Ridge, Lasso, Random Forest, Gradient Boosting, and XGBoost with 5-fold CV, then `GridSearchCV` on XGBoost (`model__*` hyperparameters because the estimator sits inside the pipeline).

**Interpretability** — SHAP summary plots on the tuned tree model (`reports/figures/shap_*.png`) to see which features push price up or down.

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
│   └── figures/
├── submissions/
├── scripts/              # helpers to regenerate plots
├── models/               # best_model.pkl (gitignored)
└── requirements.txt
```

## Setup and run

```bash
pip install -r requirements.txt

# Train + tune + save model and learning curve
python -m src.train

# Optional: regenerate EDA / SHAP figures
python scripts/generate_eda_figures.py
python scripts/generate_shap_figures.py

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

## What I’d do next

- Try stacking or blending instead of picking a single winner from the CV table
- Add target encoding or more domain features (e.g. quality × size interactions)
- Report hold-out RMSLE in dollars after `expm1`, not only log-scale RMSE
