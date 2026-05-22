# House Price Prediction — Ames Housing Dataset

Advanced regression pipeline using feature engineering, sklearn Pipelines, XGBoost, and SHAP interpretability on the Ames Iowa housing dataset.

## Results

| Model | CV RMSE (log-scale) | Notes |
|-------|---------------------|-------|
| Ridge (baseline) | 0.114 ± 0.008 | Regularised linear baseline |
| Lasso | **0.114 ± 0.007** | Best CV score among default models |
| Random Forest | 0.136 ± 0.007 | 300 trees |
| Gradient Boosting | 0.124 ± 0.007 | Sklearn GBM |
| XGBoost | 0.123 ± 0.006 | Default hyperparameters |
| **XGBoost (tuned)** | **0.118** | GridSearchCV; saved as `best_model.pkl` |

CV RMSE is computed on `log1p(SalePrice)`, equivalent to RMSLE used in the [Kaggle competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). Lower is better.

Reproduce metrics: `python -m src.train` → see `reports/cv_results.csv`.

## Key Techniques

The project uses all usable Ames features (numeric + categorical + engineered) inside a single sklearn `Pipeline` with `ColumnTransformer`, so imputation, scaling, and one-hot encoding are fit only on training folds during 5-fold cross-validation—preventing leakage into validation folds. Five models are compared with systematic `GridSearchCV` tuning on XGBoost; SHAP analysis explains predictions from the saved tree model.

## Project Structure

```
House-Price-Prediction/
├── data/
│   ├── raw/                 # train.csv, test.csv
│   └── processed/           # generated (gitignored)
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_interpretability.ipynb
├── src/
│   ├── preprocessing.py     # build_pipeline()
│   ├── feature_engineering.py
│   ├── train.py
│   └── predict.py
├── models/                  # best_model.pkl (gitignored)
├── reports/
│   ├── figures/             # EDA, learning curve, SHAP plots
│   └── cv_results.csv
├── submissions/
├── scripts/                 # figure generators
├── requirements.txt
└── docs/
    ├── UPGRADE_PLAN.md
    └── IMPLEMENTATION_PLAN.md
```

## How to Run

```bash
pip install -r requirements.txt

# Exploratory analysis (or: python scripts/generate_eda_figures.py)
jupyter notebook notebooks/01_EDA.ipynb

# Feature engineering notebook → writes data/processed/
jupyter notebook notebooks/02_feature_engineering.ipynb

# Train, tune, save model + learning curve
python -m src.train

# SHAP plots (or notebook 04)
python scripts/generate_shap_figures.py

# Kaggle submission
python -m src.predict
```

## Key Findings

- **OverallQual** has the highest correlation with SalePrice (~0.79); living area (**GrLivArea**, ~0.71) is second.
- Two **GrLivArea** outliers (large homes, low price) are removed per Dean De Cock’s recommendation before training.
- **SHAP** on tuned XGBoost highlights **OverallQual** and **TotalSF** as top drivers; higher **HouseAge** reduces predicted price.

## What I Learned

Building preprocessing inside a `Pipeline` rather than fitting transformers on the full dataset was the most important design decision—it keeps imputation and scaling statistics inside each CV fold. Log-transforming the target aligned evaluation with RMSLE and stabilised tree/linear training. Separating feature engineering into `src/feature_engineering.py` kept notebooks, training, and inference consistent.

## Documentation

- [UPGRADE_PLAN.md](docs/UPGRADE_PLAN.md) — original upgrade specification
- [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — step-by-step implementation guide with consistency checks
