"""Задача Titanic: бинарная классификация выживания."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlcourse.evaluation.metrics import binary_classification_metrics
from mlcourse.paths import DATA
from mlcourse.tasks.base import Task

RAW_DIR = DATA / "titanic" / "raw"
TARGET = "Survived"

TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare",
}

BASELINE_NUMERIC = ["Pclass", "Age", "Fare", "SibSp", "Parch"]
BASELINE_CATEGORICAL = ["Sex"]
FINAL_NUMERIC = ["Pclass", "Age", "Fare", "FamilySize", "IsAlone"]
FINAL_CATEGORICAL = ["Sex", "Embarked", "Title", "Deck"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    return train, test


def extract_title(df: pd.DataFrame) -> pd.Series:
    title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    return title.replace(TITLE_MAP)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет Title, FamilySize, IsAlone, Deck и логарифмирует Fare."""
    df = df.copy()
    df["Title"] = extract_title(df)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Deck"] = df["Cabin"].astype(str).str[0].where(df["Cabin"].notna(), "Unknown")
    df["Fare"] = np.log1p(df["Fare"])
    return df


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless инженерия признаков Titanic."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return engineer_features(X)


class TitleAgeImputer(BaseEstimator, TransformerMixin):
    """Заполняет Age медианой внутри Title; статистики learns только на train."""

    def fit(self, X, y=None):
        self.age_by_title_ = X.groupby("Title")["Age"].median()
        self.global_median_ = X["Age"].median()
        return self

    def transform(self, X):
        df = X.copy()
        fill_values = df["Title"].map(self.age_by_title_).fillna(self.global_median_)
        df["Age"] = df["Age"].fillna(fill_values)
        return df


def _one_hot() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )


def build_baseline_preprocessor(protocol: str = "baseline") -> ColumnTransformer:
    if protocol != "baseline":
        raise ValueError(f"titanic: baseline-протокол не поддерживает {protocol}")
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), BASELINE_NUMERIC),
            ("cat", _one_hot(), BASELINE_CATEGORICAL),
        ]
    )


def build_final_preprocessor(protocol: str = "final") -> Pipeline:
    if protocol != "final":
        raise ValueError(f"titanic: final-протокол не поддерживает {protocol}")
    return Pipeline(
        [
            ("features", TitanicFeatureEngineer()),
            ("age_by_title", TitleAgeImputer()),
            (
                "encode",
                ColumnTransformer(
                    transformers=[
                        (
                            "num",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="median")),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            FINAL_NUMERIC,
                        ),
                        ("cat", _one_hot(), FINAL_CATEGORICAL),
                    ]
                ),
            ),
        ]
    )


class TitanicTask(Task):
    name = "titanic"
    target = TARGET
    kind = "binary"
    stratified = True
    metric_keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
    scoring = "roc_auc"

    def load_raw(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return load_raw()

    def load_labeled(self) -> pd.DataFrame:
        return self.load_raw()[0]

    def load_unlabeled_test(self) -> pd.DataFrame:
        return self.load_raw()[1]

    def feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(columns=[self.target, "PassengerId"], errors="ignore")

    def build_preprocessor(self, protocol: str = "final", *, seed: int = 42):
        if protocol == "baseline":
            return build_baseline_preprocessor(protocol)
        return build_final_preprocessor(protocol)

    def metrics(self, y_true, y_pred, y_prob=None) -> dict[str, float | None]:
        return binary_classification_metrics(y_true, np.asarray(y_pred).ravel(), y_prob)

    def data_files(self):
        return [RAW_DIR / "train.csv", RAW_DIR / "test.csv"]

    def make_submission(self, raw_test, predictions) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "PassengerId": raw_test["PassengerId"].to_numpy(),
                "Survived": np.asarray(predictions).astype(int).ravel(),
            }
        )
