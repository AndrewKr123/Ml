"""Задача House Prices: регрессия стоимости дома."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    TargetEncoder,
)

from mlcourse.evaluation.metrics import regression_metrics
from mlcourse.paths import DATA
from mlcourse.tasks.base import Task

RAW_DIR = DATA / "house_prices" / "raw"
TARGET = "SalePrice"

# Признаки-дубли и признаки с >50% пропусков убираем, чтобы не плодить
# идеальную мультиколлинеарность.
DROP_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "MasVnrType",
    "TotRmsAbvGrd", "GarageArea", "BsmtFinSF2", "TotalBsmtSF",
    "GrLivArea", "LowQualFinSF", "GarageYrBlt",
]
AGGREGATED_COMPONENT_COLS = [
    "FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath",
    "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",
]
CATEGORICAL_NONE_COLS = [
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
]
NUMERIC_ZERO_COLS = ["MasVnrArea", "BsmtFinSF1", "BsmtUnfSF", "GarageCars"]
ORDINAL_MAPS: dict[str, list[str]] = {
    "ExterQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "HeatingQC": ["Po", "Fa", "TA", "Gd", "Ex"],
    "KitchenQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "FireplaceQu": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageQual": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": ["NA", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtExposure": ["NA", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["NA", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["NA", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "GarageFinish": ["NA", "Unf", "RFn", "Fin"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
}
ONEHOT_COLS = [
    "MSZoning", "Street", "LotShape", "LandContour", "Utilities", "LotConfig",
    "LandSlope", "Condition1", "Condition2", "BldgType", "HouseStyle",
    "RoofStyle", "RoofMatl", "Exterior1st", "Exterior2nd", "Foundation",
    "Heating", "CentralAir", "Electrical", "GarageType", "PavedDrive",
    "SaleType", "SaleCondition",
]
TARGET_ENCODE_COLS = ["Neighborhood"]
BASELINE_DROP_ALWAYS = ["Id", TARGET]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    return train, test


def get_baseline_numeric_columns(train: pd.DataFrame) -> list[str]:
    numeric = train.select_dtypes(include="number").columns.tolist()
    return [column for column in numeric if column not in BASELINE_DROP_ALWAYS]


def engineer_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Создаёт новые признаки, затем удаляет дубли и агрегированные компоненты."""
    df = df.copy()
    df["QualArea"] = df["OverallQual"] * df["GrLivArea"]
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"].fillna(0) + 0.5 * df["BsmtHalfBath"].fillna(0)
    )
    df["TotalPorchSF"] = (
        df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"] + df["ScreenPorch"]
    )
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    return df.drop(columns=DROP_COLS + AGGREGATED_COMPONENT_COLS, errors="ignore")


class HousePricesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless инженерия признаков House Prices."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return engineer_and_clean(X)


class HousePricesImputer(BaseEstimator, TransformerMixin):
    """Импутация пропусков; статистики считаются только на train-части."""

    def fit(self, X, y=None):
        self.lot_frontage_by_neighborhood_ = X.groupby("Neighborhood")["LotFrontage"].median()
        self.lot_frontage_global_ = X["LotFrontage"].median()
        self.numeric_medians_ = X.select_dtypes(include="number").median()
        modes = {}
        for column in X.select_dtypes(exclude="number").columns:
            mode = X[column].mode()
            modes[column] = mode.iloc[0] if not mode.empty else "Missing"
        self.categorical_modes_ = pd.Series(modes, dtype=object)
        return self

    def transform(self, X):
        df = X.copy()
        df["LotFrontage"] = df["LotFrontage"].fillna(
            df["Neighborhood"].map(self.lot_frontage_by_neighborhood_)
        ).fillna(self.lot_frontage_global_)
        for column in CATEGORICAL_NONE_COLS:
            if column in df.columns:
                df[column] = df[column].fillna("NA")
        for column in NUMERIC_ZERO_COLS:
            if column in df.columns:
                df[column] = df[column].fillna(0)
        for column in df.columns.intersection(self.numeric_medians_.index):
            df[column] = df[column].fillna(self.numeric_medians_[column])
        for column in df.columns.intersection(self.categorical_modes_.index):
            df[column] = df[column].fillna(self.categorical_modes_[column])
        return df


class SkewedLogTransformer(BaseEstimator, TransformerMixin):
    """log1p для числовых признаков с |skew| выше порога; список фиксируется на train."""

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        numeric = get_baseline_numeric_columns(X)
        self.skewed_columns_ = [
            column
            for column in numeric
            if column in X.columns
            and X[column].min() >= 0
            and abs(skew(X[column].dropna())) > self.threshold
        ]
        return self

    def transform(self, X):
        df = X.copy()
        for column in self.skewed_columns_:
            df[column] = np.log1p(df[column].clip(lower=0))
        return df


def get_final_feature_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    ordinal_cols = [column for column in ORDINAL_MAPS if column in df.columns]
    onehot_cols = [column for column in ONEHOT_COLS if column in df.columns]
    target_cols = [column for column in TARGET_ENCODE_COLS if column in df.columns]
    exclude = set(ordinal_cols) | set(onehot_cols) | set(target_cols) | {"Id", TARGET}
    numeric_cols = [
        column for column in df.select_dtypes(include="number").columns if column not in exclude
    ]
    return {
        "numeric": numeric_cols,
        "ordinal": ordinal_cols,
        "onehot": onehot_cols,
        "target": target_cols,
    }


def build_preprocessor_for_columns(
    feature_cols: dict[str, list[str]], *, seed: int = 42
) -> ColumnTransformer:
    ordinal_categories = [ORDINAL_MAPS[column] for column in feature_cols["ordinal"]]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", RobustScaler()),
                    ]
                ),
                feature_cols["numeric"],
            ),
            (
                "ord",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="NA")),
                        (
                            "encode",
                            OrdinalEncoder(
                                categories=ordinal_categories,
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                feature_cols["ordinal"],
            ),
            (
                "ohe",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                feature_cols["onehot"],
            ),
            (
                "target",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            TargetEncoder(
                                cv=KFold(n_splits=5, shuffle=True, random_state=seed)
                            ),
                        ),
                    ]
                ),
                feature_cols["target"],
            ),
        ]
    )


class HousePricesFinalEncoder(BaseEstimator, TransformerMixin):
    """Подбирает список признаков и обучает ColumnTransformer с target encoding."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X, y=None):
        self.feature_columns_ = get_final_feature_columns(X)
        self.encoder_ = build_preprocessor_for_columns(
            self.feature_columns_, seed=self.seed
        )
        self.encoder_.fit(X, y)
        return self

    def transform(self, X):
        return self.encoder_.transform(X)


def build_baseline_preprocessor(protocol: str = "baseline"):
    if protocol != "baseline":
        raise ValueError(f"house_prices: baseline-протокол не поддерживает {protocol}")
    return ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                make_column_selector(dtype_include="number"),
            )
        ]
    )


def build_final_preprocessor(protocol: str = "final", *, seed: int = 42) -> Pipeline:
    if protocol != "final":
        raise ValueError(f"house_prices: final-протокол не поддерживает {protocol}")
    return Pipeline(
        [
            ("features", HousePricesFeatureEngineer()),
            ("impute", HousePricesImputer()),
            ("skew", SkewedLogTransformer()),
            ("encode", HousePricesFinalEncoder(seed=seed)),
        ]
    )


class HousePricesTask(Task):
    name = "house_prices"
    target = TARGET
    kind = "regression"
    stratified = False
    metric_keys = ("mae", "rmse", "mape_pct", "rmsle", "r2")
    scoring = "neg_root_mean_squared_error"

    def load_raw(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return load_raw()

    def load_labeled(self) -> pd.DataFrame:
        return self.load_raw()[0]

    def load_unlabeled_test(self) -> pd.DataFrame:
        return self.load_raw()[1]

    def feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(columns=[self.target, "Id"], errors="ignore")

    def build_preprocessor(self, protocol: str = "final", *, seed: int = 42):
        if protocol == "baseline":
            return build_baseline_preprocessor(protocol)
        return build_final_preprocessor(protocol, seed=seed)

    def transform_target(self, y):
        return np.log1p(y)

    def inverse_target(self, predictions):
        return np.expm1(predictions)

    def metrics(self, y_true, y_pred, y_prob=None) -> dict[str, float]:
        return regression_metrics(y_true, y_pred)

    def data_files(self):
        return [RAW_DIR / "train.csv", RAW_DIR / "test.csv"]

    def make_submission(self, raw_test, predictions) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Id": raw_test["Id"].to_numpy(),
                "SalePrice": np.asarray(predictions),
            }
        )
