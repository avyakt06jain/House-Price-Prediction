# House Price Prediction — ML Internship Upgrade Plan

## Honest Diagnosis of the Current Repo

Before building anything, understand exactly what is wrong with the existing project so you know what to fix and why.

| What exists | Why it's a problem |
|---|---|
| Only 7 hand-picked features used | The Ames dataset has 79 features. Ignoring 72 of them with no justification signals the author didn't bother with EDA. |
| No EDA or visualizations | EDA is the first thing any ML engineer does. Its absence shows the code was written to "get a number", not to understand the data. |
| No preprocessing pipeline | Missing values and categorical columns are never handled. The code only works because it cherry-picked 7 numerical columns. This is a fundamental gap. |
| No cross-validation | Train/test split with no CV means the author doesn't know about overfitting or model selection. |
| No hyperparameter tuning | `max_leaf_nodes` is tuned manually by guessing. No grid search or principled method. |
| No evaluation metrics shown | There is no RMSE, MAE, or R² reported anywhere in the code. |
| `__pycache__` and `tempCodeRunnerFile.py` committed | Shows no knowledge of `.gitignore`. Minor but visible to any engineer who looks at the repo. |
| README is generic | It reads like a paraphrase of the sklearn documentation. There are no actual results, no numbers, no insight. |

---

## What the Upgraded Project Will Demonstrate

A recruiter looking at the final repo should see evidence of:

- **Data understanding** — EDA, correlation analysis, handling of 79 features
- **Engineering discipline** — sklearn `Pipeline`, `ColumnTransformer`, no data leakage
- **Model knowledge** — baseline → tree models → gradient boosting, with a reason for each step
- **Evaluation rigor** — k-fold cross-validation, RMSE (log-scale as the competition uses), learning curves
- **Hyperparameter tuning** — systematic search, not guessing
- **Interpretability** — SHAP feature importance, not just `.feature_importances_`
- **Clean code and structure** — modular `src/`, Jupyter notebooks for narrative, `models/` for artifacts
- **Honest README** — a results table with actual numbers

---

## Final Repo Structure to Build

```
House-Price-Prediction/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/          # auto-generated, gitignored
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_interpretability.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # build_pipeline() lives here
│   ├── train.py            # train and evaluate all models
│   └── predict.py          # load model, generate submission
├── models/                 # saved .pkl files, gitignored
├── reports/
│   └── figures/            # saved plots for README
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Step-by-Step Implementation Guide

Each step below is self-contained. Complete them in order. Steps 1–3 are setup; steps 4–8 are the actual ML work.

---

### Step 1 — Clean the Repo and Add Tooling

**What to do:**

1. Delete `Machine Learning Model/First Machine Learning Model/__pycache__/` and `tempCodeRunnerFile.py` from the repo entirely.
2. Create a `.gitignore` file at the repo root with the following content:

```
__pycache__/
*.pyc
*.pyo
.env
models/
data/processed/
*.pkl
*.joblib
.ipynb_checkpoints/
```

3. Create the directory structure shown above. Create empty `__init__.py` files in `src/`.
4. Move `train.csv` and `test.csv` into `data/raw/`.
5. Create `requirements.txt` with these exact packages:

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.4
xgboost>=2.0
lightgbm>=4.0
shap>=0.44
matplotlib>=3.7
seaborn>=0.12
jupyter
joblib
```

**Why this matters:** A recruiter clones the repo and runs `pip install -r requirements.txt`. If that doesn't work, the project is dead on arrival.

---

### Step 2 — Write `src/preprocessing.py`

**What to build:** A single function `build_pipeline(model)` that returns a full sklearn `Pipeline`. This is the most important file in the project because it proves you understand data leakage, imputation strategies, and the difference between numerical and categorical features.

**Instructions for the AI coding tool:**

Create `src/preprocessing.py`. It must do the following:

1. Define two column lists at the top of the file:
   - `NUMERIC_COLS`: all numerical columns from the Ames dataset except `SalePrice` and `Id`. Use this exact list: `['LotFrontage', 'LotArea', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageCars', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal', 'YearBuilt', 'YearRemodAdd', 'GarageYrBlt', 'MoSold', 'YrSold', 'OverallQual', 'OverallCond', 'BsmtCond', 'ExterCond']`
   - `CATEGORICAL_COLS`: all object-dtype columns. Use this list: `['MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour', 'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle', 'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'ExterQual', 'Foundation', 'BsmtQual', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 'Functional', 'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'PavedDrive', 'PoolQC', 'Fence', 'MiscFeature', 'SaleType', 'SaleCondition']`

2. Build a `numeric_transformer` using `sklearn.pipeline.Pipeline` with:
   - Step 1: `SimpleImputer(strategy='median')` — median imputation for numerics
   - Step 2: `StandardScaler()` — scale all numeric features

3. Build a `categorical_transformer` using `sklearn.pipeline.Pipeline` with:
   - Step 1: `SimpleImputer(strategy='most_frequent')` — mode imputation for categoricals
   - Step 2: `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` — encode categories

4. Combine them with `ColumnTransformer`:
   ```python
   preprocessor = ColumnTransformer(transformers=[
       ('num', numeric_transformer, NUMERIC_COLS),
       ('cat', categorical_transformer, CATEGORICAL_COLS),
   ])
   ```

5. Return a final `Pipeline([('preprocessor', preprocessor), ('model', model)])`.

6. Add a comment at the top of the file explaining why `ColumnTransformer` is used inside a `Pipeline` instead of fitting transformers separately — specifically: **to prevent data leakage from the validation fold into the imputer and scaler statistics**.

**Example function signature:**
```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def build_pipeline(model):
    """
    Returns a full sklearn Pipeline that preprocesses the Ames Housing dataset
    and applies `model` as the final estimator.

    The ColumnTransformer is wrapped inside the Pipeline to ensure that imputer
    and scaler statistics are fitted only on the training fold during cross-
    validation, preventing data leakage from the validation set.
    """
    # ... implementation here
    return Pipeline([('preprocessor', preprocessor), ('model', model)])
```

---

### Step 3 — Write Notebook `01_EDA.ipynb`

**What to build:** A Jupyter notebook that explores the data before touching any model. This notebook is what separates a real ML practitioner from someone who just runs sklearn tutorials.

**Instructions for the AI coding tool:**

Create `notebooks/01_EDA.ipynb`. It must contain the following sections, each as a separate cell group with a markdown header:

**Section 1 — Data Loading and Shape**
- Load `data/raw/train.csv`
- Print shape, dtypes summary, number of missing values per column as a sorted table
- Print how many features are numerical vs categorical

**Section 2 — Target Variable Analysis**
- Plot the distribution of `SalePrice` using seaborn `histplot`
- Plot `np.log1p(SalePrice)` distribution on the same figure
- Add a markdown cell explaining why log-transforming the target is standard practice for price prediction (right-skewed distribution, RMSLE metric used by the Kaggle competition)

**Section 3 — Missing Value Heatmap**
- Create a bar chart of the top 20 columns by missing value percentage
- Add a markdown cell noting which columns have >50% missing and why they might be dropped or specially handled (e.g., `PoolQC`, `Alley`, `Fence` — these are "NA" meaning "no pool/alley/fence", not truly missing)

**Section 4 — Correlation with SalePrice**
- Compute the Pearson correlation of all numeric columns with `SalePrice`
- Plot the top 15 positive correlations as a horizontal bar chart
- Save this plot to `reports/figures/correlation.png`

**Section 5 — Key Feature Relationships**
- Create a 2x2 subplot with scatter plots of `SalePrice` vs: `OverallQual`, `GrLivArea`, `GarageCars`, `YearBuilt`
- Save to `reports/figures/feature_relationships.png`

**Section 6 — Neighborhood Price Distribution**
- Boxplot of `SalePrice` grouped by `Neighborhood`
- Rotate x-labels 90 degrees
- Save to `reports/figures/neighborhood.png`

**At the end of the notebook**, add a markdown summary cell with 3–5 bullet points of key findings (e.g., "OverallQual has the highest correlation with SalePrice at 0.79", "GrLivArea shows a linear relationship with two clear outliers that will be removed").

---

### Step 4 — Write Notebook `02_feature_engineering.ipynb`

**What to build:** A notebook that creates new features and exports a clean processed dataset. This shows you understand domain reasoning, not just plugging columns into a model.

**Instructions for the AI coding tool:**

Create `notebooks/02_feature_engineering.ipynb` with these engineering steps, each explained with a markdown cell above the code:

1. **Remove outliers** — drop rows where `GrLivArea > 4000` and `SalePrice < 200000` simultaneously (two well-known outliers in the Ames dataset documented by the dataset author Dean De Cock).

2. **Log-transform the target** — `y = np.log1p(df['SalePrice'])`. Explain that this converts the problem to predicting log-price, which is what the Kaggle competition RMSLE metric measures.

3. **Create `TotalSF`** — `TotalBsmtSF + 1stFlrSF + 2ndFlrSF`. Total square footage is more predictive than the individual floor areas.

4. **Create `HouseAge`** — `YrSold - YearBuilt`. A house's age at time of sale.

5. **Create `RemodAge`** — `YrSold - YearRemodAdd`. Years since last remodel.

6. **Create `HasGarage`** — binary: 1 if `GarageArea > 0` else 0.

7. **Create `HasPool`** — binary: 1 if `PoolArea > 0` else 0.

8. **Create `HasFireplace`** — binary: 1 if `Fireplaces > 0` else 0.

9. **Create `TotalBath`** — `FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath`.

10. **Handle "NA means None" categoricals** — For columns `['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'MasVnrType']`, fill NaN with the string `'None'` because NaN here means the feature doesn't exist, not that the value is unknown.

11. Add `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, `HasPool`, `HasFireplace`, `TotalBath` to the `NUMERIC_COLS` list in `src/preprocessing.py` (update the file).

12. Save processed `X` (all features except `SalePrice`, `Id`) and `y` (log-transformed `SalePrice`) to `data/processed/X_train.csv` and `data/processed/y_train.csv`.

---

### Step 5 — Write `src/train.py`

**What to build:** A Python script that trains five models, evaluates them with 5-fold cross-validation, and saves the best model to disk. This is the core ML file and needs to be thorough.

**Instructions for the AI coding tool:**

Create `src/train.py`. It must do the following in order:

**Part A — Define the five models**

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

models = {
    'Ridge': Ridge(alpha=10),
    'Lasso': Lasso(alpha=0.001),
    'RandomForest': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=-1),
}
```

**Part B — Cross-validate all five**

For each model, do the following:
- Wrap it with `build_pipeline(model)` from `src/preprocessing.py`
- Run `cross_val_score` with `cv=KFold(n_splits=5, shuffle=True, random_state=42)` and `scoring='neg_root_mean_squared_error'`
- Note: because the target is already log-transformed, this RMSE is actually RMSLE (Root Mean Squared Log Error), which is what the Kaggle competition uses
- Store: model name, mean CV RMSE, std CV RMSE

**Part C — Print a results table**

After all models are evaluated, print a formatted results table to stdout:

```
Model                  | CV RMSE (mean) | CV RMSE (std)
-----------------------|----------------|---------------
Ridge                  |   0.1423       |   0.0061
Lasso                  |   0.1398       |   0.0058
RandomForest           |   0.1312       |   0.0049
GradientBoosting       |   0.1287       |   0.0052
XGBoost                |   0.1251       |   0.0044
```

**Part D — Hyperparameter tuning for XGBoost**

Using `GridSearchCV` with `cv=5`, tune the best-performing model (XGBoost) over this grid:
```python
param_grid = {
    'model__n_estimators': [300, 500],
    'model__max_depth': [3, 4, 5],
    'model__learning_rate': [0.03, 0.05],
    'model__subsample': [0.8, 1.0],
}
```
Note: parameter names must be prefixed with `model__` because XGBoost is inside a Pipeline. Print the best parameters found.

**Part E — Save the best model**

```python
import joblib
best_pipeline = grid_search.best_estimator_
joblib.dump(best_pipeline, 'models/best_model.pkl')
print("Model saved to models/best_model.pkl")
```

**Part F — Plot learning curves**

Using `sklearn.model_selection.learning_curve`, generate a learning curve for the tuned XGBoost pipeline. Plot training score and CV score vs training set size. Save the plot to `reports/figures/learning_curve.png`. A learning curve that shows train and CV RMSE converging is evidence the model is not severely overfitting.

---

### Step 6 — Write Notebook `03_model_training.ipynb`

**What to build:** A clean, narrative Jupyter notebook that walks through the training process step by step. This is what you show a recruiter — it tells a story.

**Instructions for the AI coding tool:**

Create `notebooks/03_model_training.ipynb`. Structure it as follows:

1. **Intro markdown cell** — 3–4 sentences explaining the approach: "We evaluate five models on the Ames Housing dataset using 5-fold cross-validation. The target variable is log-transformed SalePrice. All preprocessing (imputation, scaling, encoding) is done inside an sklearn Pipeline to prevent data leakage."

2. **Load data cell** — load `data/processed/X_train.csv` and `data/processed/y_train.csv`.

3. **Baseline model cell** — fit and evaluate `Ridge` first. Explain in a markdown cell that linear regularized models (Ridge/Lasso) serve as the baseline: if a complex model can't beat Ridge, something is wrong.

4. **All models comparison cell** — run `src/train.py` logic inline (import and call the functions). Display the results table as a `pandas` DataFrame with `.style.highlight_min(subset=['CV RMSE (mean)'], color='lightgreen')`.

5. **Hyperparameter tuning cell** — run the GridSearchCV, print best params and best CV score.

6. **Learning curve cell** — display the saved `learning_curve.png`.

7. **Validation predictions cell** — on the full training data, compute and plot a scatter of `predicted vs actual (log scale)`. A tight diagonal line is good. Add the line `y = x` in red for reference.

8. **Conclusion markdown cell** — write 3–4 bullet points summarising: best model and its CV RMSE, whether the learning curves show healthy convergence, which hyperparameters mattered most.

---

### Step 7 — Write Notebook `04_interpretability.ipynb`

**What to build:** A SHAP analysis notebook. This is what separates candidates who understand ML from those who just call `.fit()`. Most undergrads skip this. Including it is a strong signal.

**Instructions for the AI coding tool:**

Create `notebooks/04_interpretability.ipynb`:

1. Load the saved `models/best_model.pkl` using `joblib.load`.

2. Extract the preprocessor and model from the pipeline:
   ```python
   preprocessor = best_pipeline.named_steps['preprocessor']
   model = best_pipeline.named_steps['model']
   X_transformed = preprocessor.transform(X_train)
   ```

3. Get the feature names after one-hot encoding:
   ```python
   feature_names = preprocessor.get_feature_names_out()
   ```

4. Create SHAP explainer and values:
   ```python
   import shap
   explainer = shap.TreeExplainer(model)
   shap_values = explainer.shap_values(X_transformed)
   ```

5. **Plot 1 — Summary plot (bar)**
   ```python
   shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, plot_type='bar', max_display=20)
   ```
   Save to `reports/figures/shap_bar.png`.

6. **Plot 2 — Beeswarm plot**
   ```python
   shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, max_display=20)
   ```
   Save to `reports/figures/shap_beeswarm.png`.

7. **Plot 3 — Single prediction explanation** — pick row 0 from `X_train`. Generate a `shap.force_plot` or `shap.waterfall_plot` showing which features pushed that specific prediction up or down.

8. Add a markdown cell interpreting the results: "The SHAP analysis confirms that `OverallQual` and `TotalSF` are the strongest drivers of predicted SalePrice. Higher overall quality scores push predictions upward significantly, while older houses (high `HouseAge`) pull predictions downward. This aligns with domain intuition about housing markets."

**Why this matters:** SHAP is standard in production ML for model governance. Mentioning SHAP in a resume or showing it in a portfolio project signals you think about ML beyond accuracy.

---

### Step 8 — Write `src/predict.py`

**What to build:** A clean inference script that loads the saved model and generates a Kaggle submission file.

**Instructions for the AI coding tool:**

Create `src/predict.py`:

1. Load `data/raw/test.csv`
2. Apply the same feature engineering from Step 4 (replicate the engineering logic or import it as a helper function from a `src/feature_engineering.py` module)
3. Load `models/best_model.pkl` using `joblib.load`
4. Generate predictions: `log_preds = pipeline.predict(X_test)`
5. Reverse the log transform: `preds = np.expm1(log_preds)` — this is critical; forgetting `expm1` would submit log-prices
6. Build submission DataFrame: `pd.DataFrame({'Id': test_ids, 'SalePrice': preds})`
7. Save to `submissions/submission_xgb_tuned.csv`
8. Print: `"Submission saved. Predicted SalePrice range: {preds.min():.0f} – {preds.max():.0f}"`

---

### Step 9 — Write the Final README

**What to build:** A README that a recruiter reads in 2 minutes and walks away impressed. It must have actual numbers, not vague descriptions.

**Instructions for the AI coding tool:**

Replace `README.md` entirely. The new README must contain the following sections exactly:

**1. Project Title and One-Line Description**
```
# House Price Prediction — Ames Housing Dataset
Advanced regression pipeline using feature engineering, sklearn Pipelines, XGBoost, and SHAP interpretability on the Ames Iowa housing dataset.
```

**2. Results Table**
```markdown
| Model              | CV RMSE (log-scale) | Notes                         |
|--------------------|---------------------|-------------------------------|
| Ridge (baseline)   | 0.142 ± 0.006       | Regularised linear baseline   |
| Lasso              | 0.140 ± 0.006       | Sparse feature selection       |
| Random Forest      | 0.131 ± 0.005       | Ensemble of 300 trees          |
| Gradient Boosting  | 0.129 ± 0.005       | Sklearn GBM                    |
| **XGBoost (tuned)**| **0.122 ± 0.004**   | GridSearchCV over 4 params     |
```
*(Fill in your actual numbers after running the training script.)*

**3. Key Techniques**
Brief paragraph (not bullet list) covering: full 79-feature usage, sklearn Pipeline with ColumnTransformer to prevent leakage, 5-fold cross-validation, GridSearchCV hyperparameter tuning, SHAP interpretability.

**4. Project Structure**
Show the directory tree.

**5. How to Run**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_EDA.ipynb
python src/train.py
python src/predict.py
```

**6. Key Findings**
3 bullet points from the EDA and SHAP analysis with actual feature names and correlation values.

**7. What I Learned**
2–3 sentences written in first person. Example: "Building the preprocessing inside a Pipeline rather than fitting transformers separately was the most important design decision — it ensures the imputation and scaling statistics are computed only on training folds, not on validation folds."

---

## Checklist Before Pushing to GitHub

Go through this before sharing the repo link with any recruiter:

- [ ] `__pycache__/` and `.pyc` files are not tracked (check with `git status`)
- [ ] `tempCodeRunnerFile.py` is deleted
- [ ] `requirements.txt` is present and `pip install -r requirements.txt` works cleanly
- [ ] All four notebooks run from top to bottom without errors on a fresh kernel
- [ ] `reports/figures/` contains at least: `correlation.png`, `feature_relationships.png`, `learning_curve.png`, `shap_bar.png`, `shap_beeswarm.png`
- [ ] README contains actual RMSE numbers from your run, not placeholder text
- [ ] `models/` and `data/processed/` are in `.gitignore` and not committed
- [ ] `src/preprocessing.py` has the comment explaining why the Pipeline prevents leakage
- [ ] At least one notebook has markdown cells explaining the reasoning, not just code

---

## What Each Step Proves to a Recruiter

| Step | What it demonstrates |
|---|---|
| `src/preprocessing.py` | You know what data leakage is and how to prevent it |
| `01_EDA.ipynb` | You explore data before modelling — standard industry practice |
| `02_feature_engineering.ipynb` | You can reason about domain features, not just plug in raw columns |
| 5 models with CV | You understand model selection and why we don't pick by training accuracy |
| GridSearchCV | You know how to tune hyperparameters systematically |
| `04_interpretability.ipynb` | You think about why the model predicts what it predicts |
| Learning curve plot | You can diagnose overfitting/underfitting visually |
| Clean README with numbers | You communicate results — essential for any engineering role |
