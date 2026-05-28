"""Sweep SHAP thresholds and compare model CV RMSE curves."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.feature_engineering import prepare_train_data
from src.preprocessing import CATEGORICAL_COLS, NUMERIC_COLS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

THRESHOLDS = [0.001, 0.005, 0.01, 0.015, 0.02]


def get_models():
    return {
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=0.001, max_iter=10000),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, random_state=42
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            n_jobs=-1,
        ),
    }


def build_pipeline_subset(model, numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def aggregate_shap_by_original_feature(X):
    pipeline = joblib.load(MODELS / "best_model_cleaned.pkl")
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_t = preprocessor.transform(X)
    shap_values = shap.TreeExplainer(model).shap_values(X_t)
    mean_abs = np.abs(shap_values).mean(axis=0)

    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in X.columns]

    original_features = []
    original_features.extend(num_cols)

    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_encoded = cat_encoder.get_feature_names_out(cat_cols)
    for encoded_name in cat_encoded:
        matched = None
        for col in cat_cols:
            prefix = f"{col}_"
            if encoded_name.startswith(prefix):
                matched = col
                break
        if matched is None:
            matched = encoded_name.split("_", 1)[0]
        original_features.append(matched)

    shap_df = pd.DataFrame(
        {"feature": original_features, "mean_abs_shap": mean_abs}
    ).groupby("feature", as_index=False)["mean_abs_shap"].sum()
    return shap_df.sort_values("mean_abs_shap", ascending=False)


def evaluate_threshold(X, y, threshold, shap_df):
    selected = (
        shap_df.loc[shap_df["mean_abs_shap"] >= threshold, "feature"]
        .sort_values()
        .tolist()
    )
    numeric_subset = [c for c in NUMERIC_COLS if c in selected]
    categorical_subset = [c for c in CATEGORICAL_COLS if c in selected]
    X_sel = X[selected]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, model in get_models().items():
        pipe = build_pipeline_subset(model, numeric_subset, categorical_subset)
        scores = cross_val_score(
            pipe,
            X_sel,
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        rmse = -scores
        rows.append(
            {
                "threshold": threshold,
                "feature_count": len(selected),
                "Model": name,
                "CV RMSE (mean)": rmse.mean(),
                "CV RMSE (std)": rmse.std(),
            }
        )

    xgb_pipe = build_pipeline_subset(
        XGBRegressor(random_state=42, n_jobs=-1), numeric_subset, categorical_subset
    )
    grid = GridSearchCV(
        xgb_pipe,
        {
            "model__n_estimators": [300, 500],
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.03, 0.05],
            "model__subsample": [0.8, 1.0],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_sel, y)
    rows.append(
        {
            "threshold": threshold,
            "feature_count": len(selected),
            "Model": "XGBoost (tuned)",
            "CV RMSE (mean)": -grid.best_score_,
            "CV RMSE (std)": np.nan,
        }
    )
    return rows


def plot_curves(results_df):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    for model in [
        "Ridge",
        "Lasso",
        "RandomForest",
        "GradientBoosting",
        "XGBoost",
        "XGBoost (tuned)",
    ]:
        sub = results_df[results_df["Model"] == model].sort_values("threshold")
        plt.plot(
            sub["threshold"],
            sub["CV RMSE (mean)"],
            marker="o",
            linewidth=2,
            label=model,
        )

    plt.xlabel("SHAP threshold")
    plt.ylabel("CV RMSE (log-scale)")
    plt.title("Model performance vs SHAP threshold (cleaned data)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = FIGURES / "model_rmse_vs_shap_threshold.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    X, y = prepare_train_data(str(ROOT / "data" / "raw" / "train.csv"), cleaned=True)
    shap_df = aggregate_shap_by_original_feature(X)
    shap_df.to_csv(REPORTS / "shap_feature_importance_cleaned.csv", index=False)

    all_rows = []
    for threshold in THRESHOLDS:
        all_rows.extend(evaluate_threshold(X, y, threshold, shap_df))

    results_df = pd.DataFrame(all_rows).sort_values(["threshold", "Model"])
    results_path = REPORTS / "cv_results_shap_threshold_sweep.csv"
    results_df.to_csv(results_path, index=False)

    fig_path = plot_curves(results_df)

    # Find crossover where XGBoost starts beating Lasso
    pivot = results_df.pivot_table(
        index="threshold", columns="Model", values="CV RMSE (mean)", aggfunc="first"
    ).reset_index()
    pivot["xgb_beats_lasso"] = pivot["XGBoost"] < pivot["Lasso"]
    pivot["xgb_tuned_beats_lasso"] = pivot["XGBoost (tuned)"] < pivot["Lasso"]
    pivot.to_csv(REPORTS / "shap_threshold_crossover_summary.csv", index=False)

    first_xgb = pivot.loc[pivot["xgb_beats_lasso"], "threshold"]
    first_xgb_tuned = pivot.loc[pivot["xgb_tuned_beats_lasso"], "threshold"]

    print(f"Saved sweep results: {results_path}")
    print(f"Saved plot: {fig_path}")
    print("\nThreshold summary:")
    print(pivot.to_string(index=False))
    print(
        "\nFirst threshold where XGBoost beats Lasso:",
        "none" if first_xgb.empty else f"{first_xgb.iloc[0]:.3f}",
    )
    print(
        "First threshold where tuned XGBoost beats Lasso:",
        "none" if first_xgb_tuned.empty else f"{first_xgb_tuned.iloc[0]:.3f}",
    )


if __name__ == "__main__":
    main()
