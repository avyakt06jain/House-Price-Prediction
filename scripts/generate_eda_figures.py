"""Generate EDA figures for notebooks and README."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(ROOT / "data/raw/train.csv")

# Correlation with SalePrice
numeric = train.select_dtypes(include=[np.number])
corr = numeric.corr(numeric_only=True)["SalePrice"].drop("SalePrice").sort_values()
top15 = corr.tail(15)

plt.figure(figsize=(8, 6))
top15.plot(kind="barh")
plt.xlabel("Pearson correlation with SalePrice")
plt.title("Top 15 features correlated with SalePrice")
plt.tight_layout()
plt.savefig(FIGURES / "correlation.png", dpi=150)
plt.close()

# Feature relationships
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.ravel(), ["OverallQual", "GrLivArea", "GarageCars", "YearBuilt"]):
    ax.scatter(train[col], train["SalePrice"], alpha=0.4, s=12)
    ax.set_xlabel(col)
    ax.set_ylabel("SalePrice")
plt.tight_layout()
plt.savefig(FIGURES / "feature_relationships.png", dpi=150)
plt.close()

# Neighborhood boxplot
plt.figure(figsize=(14, 5))
sns.boxplot(data=train, x="Neighborhood", y="SalePrice")
plt.xticks(rotation=90)
plt.title("SalePrice by Neighborhood")
plt.tight_layout()
plt.savefig(FIGURES / "neighborhood.png", dpi=150)
plt.close()

print("EDA figures saved to", FIGURES)
