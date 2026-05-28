"""Train and evaluate models with 5-fold CV; tune XGBoost; save best model."""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    learning_curve,
)
from xgboost import XGBRegressor

from src.feature_engineering import prepare_train_data
from src.preprocessing import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
PROCESSED_DIR = ROOT / "data" / "processed"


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


def cross_validate_models(X, y):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for name, model in get_models().items():
        pipeline = build_pipeline(model)
        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        rmse = -scores
        results.append(
            {
                "Model": name,
                "CV RMSE (mean)": rmse.mean(),
                "CV RMSE (std)": rmse.std(),
            }
        )

    return pd.DataFrame(results)


def print_results_table(df):
    print(f"\n{'Model':<22} | {'CV RMSE (mean)':^14} | {'CV RMSE (std)':^14}")
    print("-" * 56)
    for _, row in df.iterrows():
        print(
            f"{row['Model']:<22} | {row['CV RMSE (mean)']:>14.4f} | "
            f"{row['CV RMSE (std)']:>14.4f}"
        )


def tune_xgboost(X, y):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pipeline = build_pipeline(
        XGBRegressor(random_state=42, n_jobs=-1)
    )
    param_grid = {
        "model__n_estimators": [300, 500],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05],
        "model__subsample": [0.8, 1.0],
    }
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X, y)
    print("\nBest parameters:", grid_search.best_params_)
    print(f"Best CV RMSE: {-grid_search.best_score_:.4f}")
    return grid_search


def plot_learning_curve(pipeline, X, y, save_path):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.1, 1.0, 8),
        n_jobs=-1,
    )

    train_rmse = -train_scores.mean(axis=1)
    val_rmse = -val_scores.mean(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_rmse, "o-", label="Training RMSE")
    plt.plot(train_sizes, val_rmse, "o-", label="CV RMSE")
    plt.xlabel("Training samples")
    plt.ylabel("RMSE (log-scale)")
    plt.title("Learning Curve — Tuned XGBoost")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Learning curve saved to {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cleaned",
        action="store_true",
        help="Run training on cleaned dataset variant.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    variant = "cleaned" if args.cleaned else "baseline"
    X, y = prepare_train_data(
        str(ROOT / "data" / "raw" / "train.csv"),
        cleaned=args.cleaned,
    )
    x_name = "X_train_cleaned.csv" if args.cleaned else "X_train.csv"
    y_name = "y_train_cleaned.csv" if args.cleaned else "y_train.csv"
    X.to_csv(PROCESSED_DIR / x_name, index=False)
    y.to_frame("SalePrice_log").to_csv(PROCESSED_DIR / y_name, index=False)

    print(f"Cross-validating models ({variant})...")
    results_df = cross_validate_models(X, y)
    print_results_table(results_df)

    print(f"\nHyperparameter tuning for XGBoost ({variant})...")
    grid_search = tune_xgboost(X, y)
    best_pipeline = grid_search.best_estimator_

    model_name = "best_model_cleaned.pkl" if args.cleaned else "best_model.pkl"
    model_path = MODELS_DIR / model_name
    joblib.dump(best_pipeline, model_path)
    print(f"Model saved to {model_path}")

    plot_learning_curve(
        best_pipeline,
        X,
        y,
        FIGURES_DIR / (
            "learning_curve_cleaned.png" if args.cleaned else "learning_curve.png"
        ),
    )

    results_path = ROOT / "reports" / (
        "cv_results_cleaned.csv" if args.cleaned else "cv_results.csv"
    )
    tuned_rmse = -grid_search.best_score_
    tuned_row = pd.DataFrame(
        [
            {
                "Model": "XGBoost (tuned)",
                "CV RMSE (mean)": tuned_rmse,
                "CV RMSE (std)": np.nan,
            }
        ]
    )
    full_results = pd.concat([results_df, tuned_row], ignore_index=True)
    full_results.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
