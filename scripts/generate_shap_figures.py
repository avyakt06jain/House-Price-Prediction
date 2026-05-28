"""Generate SHAP interpretability figures."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import shap

from src.feature_engineering import prepare_train_data

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--cleaned",
    action="store_true",
    help="Use cleaned dataset variant and cleaned trained model.",
)
args = parser.parse_args()

X_train, _ = prepare_train_data(
    str(ROOT / "data/raw/train.csv"),
    cleaned=args.cleaned,
)
model_file = "best_model_cleaned.pkl" if args.cleaned else "best_model.pkl"
pipeline = joblib.load(ROOT / "models" / model_file)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]
X_transformed = preprocessor.transform(X_train)
feature_names = preprocessor.get_feature_names_out()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_transformed)

plt.figure()
shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False,
)
plt.tight_layout()
bar_name = "shap_bar_cleaned.png" if args.cleaned else "shap_bar.png"
plt.savefig(FIGURES / bar_name, dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    max_display=20,
    show=False,
)
plt.tight_layout()
beeswarm_name = "shap_beeswarm_cleaned.png" if args.cleaned else "shap_beeswarm.png"
plt.savefig(FIGURES / beeswarm_name, dpi=150, bbox_inches="tight")
plt.close()

print("SHAP figures saved to", FIGURES)
