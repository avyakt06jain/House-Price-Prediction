"""Load tuned model and generate Kaggle submission."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import prepare_test_data

ROOT = Path(__file__).resolve().parents[1]


def main():
    test_path = ROOT / "data" / "raw" / "test.csv"
    model_path = ROOT / "models" / "best_model.pkl"
    output_path = ROOT / "submissions" / "submission_xgb_tuned.csv"

    X_test, test_ids = prepare_test_data(str(test_path))
    pipeline = joblib.load(model_path)

    log_preds = pipeline.predict(X_test)
    preds = np.expm1(log_preds)

    submission = pd.DataFrame({"Id": test_ids, "SalePrice": preds})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    print(
        f"Submission saved. Predicted SalePrice range: "
        f"{preds.min():.0f} – {preds.max():.0f}"
    )
    print(f"File: {output_path}")


if __name__ == "__main__":
    main()
