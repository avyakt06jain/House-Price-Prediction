"""Run cleaned-data training after SHAP-based feature filtering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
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
MODELS = ROOT / "models"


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


def aggregate_feature_shap(cleaned_model_path, X):
    pipeline = joblib.load(cleaned_model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_t = preprocessor.transform(X)
    shap_values = shap.TreeExplainer(model).shap_values(X_t)
    mean_abs = np.abs(shap_values).mean(axis=0)

    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in X.columns]

    # Build mapping transformed-column -> original feature.
    original_features = []
    original_features.extend(num_cols)
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_encoded = cat_encoder.get_feature_names_out(cat_cols)
    for encoded_name in cat_encoded:
        matched = None
        for c in cat_cols:
            prefix = f"{c}_"
            if encoded_name.startswith(prefix):
                matched = c
                break
        if matched is None:
            matched = encoded_name.split("_", 1)[0]
        original_features.append(matched)

    agg = pd.DataFrame(
        {"feature": original_features, "mean_abs_shap": mean_abs}
    ).groupby("feature", as_index=False)["mean_abs_shap"].sum()
    agg = agg.sort_values("mean_abs_shap", ascending=False)
    return agg


def evaluate_filtered_models(X, y, selected_features):
    numeric_subset = [c for c in NUMERIC_COLS if c in selected_features]
    categorical_subset = [c for c in CATEGORICAL_COLS if c in selected_features]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in get_models().items():
        pipe = build_pipeline_subset(model, numeric_subset, categorical_subset)
        scores = cross_val_score(
            pipe,
            X[selected_features],
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        rmse = -scores
        rows.append(
            {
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
        verbose=1,
    )
    grid.fit(X[selected_features], y)
    rows.append(
        {
            "Model": "XGBoost (tuned)",
            "CV RMSE (mean)": -grid.best_score_,
            "CV RMSE (std)": np.nan,
        }
    )
    return pd.DataFrame(rows), grid


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    X, y = prepare_train_data(str(ROOT / "data" / "raw" / "train.csv"), cleaned=True)

    shap_summary = aggregate_feature_shap(MODELS / "best_model_cleaned.pkl", X)
    shap_summary.to_csv(REPORTS / "shap_feature_importance_cleaned.csv", index=False)

    threshold = 0.02
    selected = (
        shap_summary.loc[shap_summary["mean_abs_shap"] >= threshold, "feature"]
        .sort_values()
        .tolist()
    )
    pd.DataFrame({"selected_feature": selected}).to_csv(
        REPORTS / "selected_features_shap_ge_0_02.csv", index=False
    )

    results, grid = evaluate_filtered_models(X, y, selected)
    results.to_csv(REPORTS / "cv_results_cleaned_shap_filtered.csv", index=False)
    joblib.dump(grid.best_estimator_, MODELS / "best_model_cleaned_shap_filtered.pkl")

    print(f"Selected features count (SHAP >= {threshold}): {len(selected)}")
    print("Selected features:")
    print(", ".join(selected))
    print("\nResults:")
    print(results.to_string(index=False))
    print("\nBest tuned XGBoost params:")
    print(grid.best_params_)


if __name__ == "__main__":
    main()
