"""Задача Iris: многоклассовая классификация."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from mlcourse.evaluation.metrics import multiclass_classification_metrics
from mlcourse.paths import DATA
from mlcourse.tasks.base import Task

RAW_DIR = DATA / "iris" / "raw"

IRIS_NUMERIC = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

SKLEARN_COLUMN_MAP = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
    "target": "target",
}
KAGGLE_COLUMN_MAP = {
    "Id": "id",
    "id": "id",
    "SepalLengthCm": "sepal_length",
    "SepalWidthCm": "sepal_width",
    "PetalLengthCm": "petal_length",
    "PetalWidthCm": "petal_width",
    "Species": "species",
    "species": "species",
}
SPECIES_TO_TARGET = {"setosa": 0, "versicolor": 1, "virginica": 2}
TARGET_NAMES = ["setosa", "versicolor", "virginica"]
NON_FEATURE_COLUMNS = {"id", "species", "target"}


def standardize_iris(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map = {}
    for column in df.columns:
        name = str(column).strip()
        if name in SKLEARN_COLUMN_MAP:
            rename_map[column] = SKLEARN_COLUMN_MAP[name]
        elif name in KAGGLE_COLUMN_MAP:
            rename_map[column] = KAGGLE_COLUMN_MAP[name]
    df = df.rename(columns=rename_map)
    df.columns = [str(column).lower() for column in df.columns]

    if "species" in df.columns:
        df["species"] = (
            df["species"]
            .astype(str)
            .str.lower()
            .str.replace("iris-", "", regex=False)
            .str.strip()
        )
    if "target" not in df.columns and "species" in df.columns:
        df["target"] = df["species"].map(SPECIES_TO_TARGET)
    if "target" in df.columns and "species" not in df.columns:
        target_to_species = {value: key for key, value in SPECIES_TO_TARGET.items()}
        df["species"] = df["target"].map(target_to_species)
    return df


class IrisTask(Task):
    name = "iris"
    target = "target"
    kind = "multiclass"
    stratified = True
    metric_keys = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_ovr",
    )
    scoring = "accuracy"

    def load_raw(self) -> pd.DataFrame:
        for filename in ("Iris.csv", "iris.csv", "train.csv"):
            path = RAW_DIR / filename
            if path.exists():
                return standardize_iris(pd.read_csv(path))
        iris = load_iris(as_frame=True)
        return standardize_iris(iris.frame)

    def load_labeled(self) -> pd.DataFrame:
        return self.load_raw()

    def feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in frame.columns])

    def build_preprocessor(self, protocol: str = "final", *, seed: int = 42):
        if protocol not in {"baseline", "final"}:
            raise ValueError(f"iris: неизвестный протокол preprocessing: {protocol}")
        numeric = Pipeline([("scale", RobustScaler())])
        return ColumnTransformer(
            transformers=[("num", numeric, IRIS_NUMERIC)],
            remainder="drop",
        )

    def metrics(self, y_true, y_pred, y_prob=None) -> dict[str, float | None]:
        return multiclass_classification_metrics(y_true, y_pred, y_prob)

    def data_files(self):
        return [path for path in RAW_DIR.glob("*.csv") if path.exists()]
