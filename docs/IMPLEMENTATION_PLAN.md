# Implementation Plan — House Price Prediction Upgrade

This document is the actionable implementation guide derived from [UPGRADE_PLAN.md](UPGRADE_PLAN.md). Steps are ordered; each step lists deliverables, dependencies, and consistency checks.

---

## Gap Analysis (Current → Target)

| Gap | Fix |
|-----|-----|
| 7 hand-picked features | Use full feature set via `NUMERIC_COLS` + `CATEGORICAL_COLS` + engineered features |
| No EDA | `notebooks/01_EDA.ipynb` + `reports/figures/` |
| No preprocessing pipeline | `src/preprocessing.py` with `ColumnTransformer` inside `Pipeline` |
| No CV / tuning / metrics | `src/train.py` with 5-fold CV + `GridSearchCV` |
| No interpretability | `notebooks/04_interpretability.ipynb` + SHAP plots |
| Junk in repo | `.gitignore`, remove `__pycache__`, `tempCodeRunnerFile.py` |
| Generic README | `README.md` with measured CV RMSE values |

---

## Step-by-Step Implementation

### Step 1 — Repo hygiene and layout ✅

**Actions:**
1. Add `.gitignore` (`__pycache__/`, `models/`, `data/processed/`, `.ipynb_checkpoints/`, etc.)
2. Create `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `reports/figures/`, `submissions/`
3. Copy `train.csv` / `test.csv` → `data/raw/`
4. Add `requirements.txt`
5. Remove `__pycache__/` and `tempCodeRunnerFile.py` from old model folder

**Verify:** `pip install -r requirements.txt` succeeds; `git status` shows no `.pyc` files.

---

### Step 2 — Preprocessing pipeline ✅

**File:** `src/preprocessing.py`

**Actions:**
1. Define `NUMERIC_COLS` and `CATEGORICAL_COLS` (ordinal quality cols `BsmtCond`, `ExterCond` are categorical in raw data)
2. Implement `build_pipeline(model)` with median imputation + scaling (numeric) and mode imputation + one-hot (categorical)
3. Document leakage prevention in file header comment

**Consistency:** Same column lists used by `train.py`, `predict.py`, and notebooks.

**Verify:** `build_pipeline(Ridge()).fit(X, y)` runs without dtype errors.

---

### Step 3 — Feature engineering module ✅

**File:** `src/feature_engineering.py`

**Actions:**
1. Outlier removal: `GrLivArea > 4000` & `SalePrice < 200000`
2. Engineered features: `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, `HasPool`, `HasFireplace`, `TotalBath`
3. NA-as-None fill for pool/garage/basement categoricals
4. `prepare_train_data()` / `prepare_test_data()` for train and inference

**Consistency:** `02_feature_engineering.ipynb` calls the same functions; `predict.py` uses `prepare_test_data()`.

**Verify:** Processed CSVs written to `data/processed/`; row count = 1458 (2 outliers removed).

---

### Step 4 — EDA notebook and figures ✅

**Files:** `notebooks/01_EDA.ipynb`, `scripts/generate_eda_figures.py`

**Actions:** Load data, target distribution (raw + log), missingness bar chart, correlation bar chart, scatter grid, neighborhood boxplot.

**Outputs:** `reports/figures/correlation.png`, `feature_relationships.png`, `neighborhood.png`

**Verify:** Figures exist and match notebook paths (`ROOT = Path('..').resolve()`).

---

### Step 5 — Training script ✅

**File:** `src/train.py`

**Actions:**
1. Cross-validate Ridge, Lasso, RandomForest, GradientBoosting, XGBoost
2. `GridSearchCV` on XGBoost pipeline (`model__*` param prefix)
3. Save `models/best_model.pkl`, `reports/cv_results.csv`, `learning_curve.png`

**Run:**
```bash
cd /path/to/House-Price-Prediction
python -m src.train
```

**Verify:** Printed table + `reports/cv_results.csv` contain matching numbers.

---

### Step 6 — Training notebook ✅

**File:** `notebooks/03_model_training.ipynb`

**Actions:** Load processed data, show baseline Ridge, display `cv_results.csv` with highlight, show learning curve image.

**Consistency:** Reads `reports/cv_results.csv` produced by `src/train.py` — never hard-code placeholder metrics.

---

### Step 7 — SHAP interpretability ✅

**Files:** `notebooks/04_interpretability.ipynb`, `scripts/generate_shap_figures.py`

**Actions:** Load `best_model.pkl`, TreeExplainer on transformed features, save `shap_bar.png`, `shap_beeswarm.png`.

**Run:**
```bash
python scripts/generate_shap_figures.py
```

---

### Step 8 — Inference script ✅

**File:** `src/predict.py`

**Actions:** `prepare_test_data()` → predict log prices → `np.expm1` → `submissions/submission_xgb_tuned.csv`

**Run:**
```bash
python -m src.predict
```

**Verify:** SalePrice range is realistic (~$43k–$638k on test set).

---

### Step 9 — README with real results ✅

**File:** `README.md`

**Actions:** Replace generic sklearn tutorial text with results table from `reports/cv_results.csv`, project tree, run instructions, EDA/SHAP findings.

**Rule:** Re-run `python -m src.train` after any pipeline change and update README numbers.

---

## Cross-File Consistency Checklist

| Check | Status |
|-------|--------|
| `feature_engineering.py` used by train, predict, notebook 02 | ✅ |
| `preprocessing.py` column lists include engineered numerics | ✅ |
| `BsmtCond` / `ExterCond` in categorical (object dtype in CSV) | ✅ |
| `MSSubClass`, `GarageCond` assigned to categorical | ✅ |
| CV metrics in README match `reports/cv_results.csv` | ✅ |
| Figures referenced in README/notebooks exist under `reports/figures/` | ✅ |
| `models/` and `data/processed/` gitignored | ✅ |

---

## Execution Order (for fresh clone)

```bash
pip install -r requirements.txt
python scripts/generate_eda_figures.py      # optional if running 01_EDA.ipynb
jupyter notebook notebooks/01_EDA.ipynb     # or run all notebooks
python -m src.train
python scripts/generate_shap_figures.py
python -m src.predict
```

---

## Measured Results (this run)

| Model | CV RMSE (log-scale) | Std |
|-------|---------------------|-----|
| Ridge | 0.114 | 0.008 |
| Lasso | **0.114** | 0.007 |
| Random Forest | 0.136 | 0.007 |
| Gradient Boosting | 0.124 | 0.007 |
| XGBoost | 0.123 | 0.006 |
| XGBoost (tuned) | 0.118 | — |

*Lower is better. Target is log(`SalePrice`); RMSE ≈ RMSLE.*

**Note:** Linear models (Lasso) edged tree ensembles on this pipeline. Tuned XGBoost is still saved for SHAP (TreeExplainer) and submission generation.

---

## Legacy Code

The original `Machine Learning Model/` folder (7-feature Decision Tree / Random Forest scripts) remains for history but is **not** part of the upgraded pipeline. New work lives under `src/` and `notebooks/`.
