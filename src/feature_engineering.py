import numpy as np
import pandas as pd

NA_MEANS_NONE_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]


def engineer_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Apply feature engineering consistent with 02_feature_engineering.ipynb."""
    out = df.copy()

    if is_train:
        out = out[~((out["GrLivArea"] > 4000) & (out["SalePrice"] < 200000))]

    for col in NA_MEANS_NONE_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("None")

    out["TotalSF"] = out["TotalBsmtSF"] + out["1stFlrSF"] + out["2ndFlrSF"]
    out["HouseAge"] = out["YrSold"] - out["YearBuilt"]
    out["RemodAge"] = out["YrSold"] - out["YearRemodAdd"]
    out["HasGarage"] = (out["GarageArea"] > 0).astype(int)
    out["HasPool"] = (out["PoolArea"] > 0).astype(int)
    out["HasFireplace"] = (out["Fireplaces"] > 0).astype(int)
    out["TotalBath"] = (
        out["FullBath"]
        + 0.5 * out["HalfBath"]
        + out["BsmtFullBath"]
        + 0.5 * out["BsmtHalfBath"]
    )

    return out


OUTLIER_CAP_COLS = [
    "LotFrontage",
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "ScreenPorch",
    "MiscVal",
    "TotalSF",
    "TotalBath",
]


def clean_features(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Apply robust cleaning before model training/inference.

    - Drop duplicates in train split
    - Enforce non-negative age-style engineered features
    - Winsorize long-tailed numeric columns using 1st/99th percentiles
    """
    out = df.copy()

    if is_train:
        out = out.drop_duplicates()

    for col in ("HouseAge", "RemodAge"):
        if col in out.columns:
            out[col] = out[col].clip(lower=0)

    for col in OUTLIER_CAP_COLS:
        if col in out.columns:
            lo = out[col].quantile(0.01)
            hi = out[col].quantile(0.99)
            out[col] = out[col].clip(lower=lo, upper=hi)

    return out


def prepare_train_data(
    train_path: str = "data/raw/train.csv",
    cleaned: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load raw train data, engineer features, return X and log-transformed y."""
    df = pd.read_csv(train_path)
    df = engineer_features(df, is_train=True)
    if cleaned:
        df = clean_features(df, is_train=True)
    y = np.log1p(df["SalePrice"])
    X = df.drop(columns=["SalePrice", "Id"], errors="ignore")
    return X, y


def prepare_test_data(
    test_path: str = "data/raw/test.csv",
    cleaned: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load raw test data, engineer features, return X and Id."""
    df = pd.read_csv(test_path)
    ids = df["Id"]
    df = engineer_features(df, is_train=False)
    if cleaned:
        df = clean_features(df, is_train=False)
    X = df.drop(columns=["Id"], errors="ignore")
    return X, ids
