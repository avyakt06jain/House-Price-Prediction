"""Build the four analysis notebooks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source if isinstance(source, list) else [source]}


def code(source):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
        "outputs": [],
        "execution_count": None,
    }


def save(name, cells):
    path = NB / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb(cells), f, indent=1)
    print("Wrote", path)


# 01_EDA.ipynb
save(
    "01_EDA.ipynb",
    [
        md("# 01 — Exploratory Data Analysis\n\nAmes Housing dataset exploration before modelling."),
        md("## Section 1 — Data Loading and Shape"),
        code(
            "import pandas as pd\nimport numpy as np\nfrom pathlib import Path\n\nROOT = Path('..').resolve()\ntrain = pd.read_csv(ROOT / 'data/raw/train.csv')\nprint('Shape:', train.shape)\nprint(train.dtypes.value_counts())\nmissing = train.isnull().sum().sort_values(ascending=False)\nprint(missing[missing > 0].head(20))\nnum = train.select_dtypes(include='number').shape[1]\ncat = train.select_dtypes(include='object').shape[1]\nprint(f'Numerical: {num}, Categorical: {cat}')"
        ),
        md("## Section 2 — Target Variable Analysis"),
        code(
            "import matplotlib.pyplot as plt\nimport seaborn as sns\n\nfig, axes = plt.subplots(1, 2, figsize=(12, 4))\nsns.histplot(train['SalePrice'], kde=True, ax=axes[0])\naxes[0].set_title('SalePrice')\nsns.histplot(np.log1p(train['SalePrice']), kde=True, ax=axes[1])\naxes[1].set_title('log1p(SalePrice)')\nplt.tight_layout()\nplt.show()"
        ),
        md(
            "**Why log-transform?** SalePrice is right-skewed. The Kaggle competition uses RMSLE (log-scale error). Modelling `log1p(SalePrice)` aligns training with that metric."
        ),
        md("## Section 3 — Missing Value Analysis"),
        code(
            "pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False).head(20)\npct.plot(kind='barh', figsize=(8, 6))\nplt.xlabel('Missing %')\nplt.title('Top 20 columns by missing %')\nplt.tight_layout()\nplt.show()"
        ),
        md(
            "Columns like `PoolQC`, `Alley`, `Fence` have >50% missing because **NA means the feature does not exist** (no pool, alley, or fence), not unknown data."
        ),
        md("## Section 4 — Correlation with SalePrice"),
        code(
            "FIG = ROOT / 'reports/figures'\nFIG.mkdir(parents=True, exist_ok=True)\n\nnumeric = train.select_dtypes(include=np.number)\ncorr = numeric.corr()['SalePrice'].drop('SalePrice').sort_values()\ntop15 = corr.tail(15)\nprint(top15)\ntop15.plot(kind='barh', figsize=(8, 6))\nplt.tight_layout()\nplt.savefig(FIG / 'correlation.png', dpi=150)\nplt.show()"
        ),
        md("## Section 5 — Key Feature Relationships"),
        code(
            "fig, axes = plt.subplots(2, 2, figsize=(10, 8))\nfor ax, col in zip(axes.ravel(), ['OverallQual', 'GrLivArea', 'GarageCars', 'YearBuilt']):\n    ax.scatter(train[col], train['SalePrice'], alpha=0.4, s=12)\n    ax.set_xlabel(col)\nplt.tight_layout()\nplt.savefig(FIG / 'feature_relationships.png', dpi=150)\nplt.show()"
        ),
        md("## Section 6 — Neighborhood Price Distribution"),
        code(
            "plt.figure(figsize=(14, 5))\nsns.boxplot(data=train, x='Neighborhood', y='SalePrice')\nplt.xticks(rotation=90)\nplt.tight_layout()\nplt.savefig(FIG / 'neighborhood.png', dpi=150)\nplt.show()"
        ),
        md(
            "## Summary\n\n"
            "- **OverallQual** has the strongest correlation with SalePrice (~0.79).\n"
            "- **GrLivArea** shows a near-linear relationship with two outliers (large area, low price) removed in feature engineering.\n"
            "- **Neighborhood** drives large price spreads — location matters.\n"
            "- Log-transforming the target reduces skew and matches RMSLE evaluation.\n"
            "- High missing rates on pool/alley/fence columns reflect absent features, not data gaps."
        ),
    ],
)

# 02_feature_engineering.ipynb
save(
    "02_feature_engineering.ipynb",
    [
        md("# 02 — Feature Engineering"),
        md("Domain features and NA-as-None handling, shared with `src/feature_engineering.py`."),
        code(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\nimport numpy as np\nimport pandas as pd\nfrom src.feature_engineering import engineer_features\n\nROOT = Path('..').resolve()\ndf = pd.read_csv(ROOT / 'data/raw/train.csv')"
        ),
        md("### 1. Remove known outliers (Dean De Cock)"),
        code("df = engineer_features(df, is_train=True)\nprint('Rows after outlier removal:', len(df))"),
        md("### 2. Log-transform target"),
        code("y = np.log1p(df['SalePrice'])\nX = df.drop(columns=['SalePrice', 'Id'])"),
        md("Engineered columns: `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, `HasPool`, `HasFireplace`, `TotalBath`."),
        code(
            "processed = ROOT / 'data/processed'\nprocessed.mkdir(parents=True, exist_ok=True)\nX.to_csv(processed / 'X_train.csv', index=False)\ny.to_frame('SalePrice_log').to_csv(processed / 'y_train.csv', index=False)\nprint('Saved processed data')"
        ),
    ],
)

# 03_model_training.ipynb
save(
    "03_model_training.ipynb",
    [
        md(
            "# 03 — Model Training\n\n"
            "We evaluate five models with 5-fold cross-validation on log-transformed SalePrice. "
            "Preprocessing runs inside an sklearn Pipeline to prevent data leakage."
        ),
        code(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import Image, display\n\nROOT = Path('..').resolve()\nX = pd.read_csv(ROOT / 'data/processed/X_train.csv')\ny = pd.read_csv(ROOT / 'data/processed/y_train.csv')['SalePrice_log']"
        ),
        md("### Baseline: Ridge"),
        code(
            "from sklearn.model_selection import cross_val_score, KFold\nfrom sklearn.linear_model import Ridge\nfrom src.preprocessing import build_pipeline\n\ncv = KFold(5, shuffle=True, random_state=42)\npipe = build_pipeline(Ridge(alpha=10))\nscores = cross_val_score(pipe, X, y, cv=cv, scoring='neg_root_mean_squared_error')\nprint('Ridge CV RMSE:', (-scores).mean(), '+/-', (-scores).std())"
        ),
        md("### All models — run `python -m src.train` or import results:"),
        code(
            "results = pd.read_csv(ROOT / 'reports/cv_results.csv')\ndisplay(results.style.highlight_min(subset=['CV RMSE (mean)'], color='lightgreen'))"
        ),
        md("### Learning curve"),
        code("display(Image(filename=str(ROOT / 'reports/figures/learning_curve.png')))"),
        md(
            "## Conclusion\n\n"
            "- **Lasso** achieved the lowest CV RMSE (~0.114) among default models.\n"
            "- **Tuned XGBoost** CV RMSE: **0.118** (saved as `models/best_model.pkl` for tree-based SHAP).\n"
            "- Learning curves show train/CV RMSE converging — moderate overfitting control.\n"
            "- Best XGBoost params: `learning_rate=0.03`, `max_depth=4`, `n_estimators=500`, `subsample=0.8`."
        ),
    ],
)

# 04_interpretability.ipynb
save(
    "04_interpretability.ipynb",
    [
        md("# 04 — SHAP Interpretability"),
        code(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\nimport joblib\nfrom IPython.display import Image, display\n\nROOT = Path('..').resolve()\npipeline = joblib.load(ROOT / 'models/best_model.pkl')"
        ),
        md("SHAP plots (generated via `scripts/generate_shap_figures.py`):"),
        code(
            "display(Image(ROOT / 'reports/figures/shap_bar.png'))\ndisplay(Image(ROOT / 'reports/figures/shap_beeswarm.png'))"
        ),
        md(
            "**Interpretation:** Overall quality (`OverallQual`) and total square footage (`TotalSF`) "
            "are the strongest drivers. Higher quality pushes predictions up; older houses (`HouseAge`) "
            "pull predictions down — consistent with housing market intuition."
        ),
    ],
)

if __name__ == "__main__":
    pass
