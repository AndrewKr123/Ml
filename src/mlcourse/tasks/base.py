"""Контракт задачи: данные, сплиты, preprocessing и метрики.

Классические модели и нейросети используют один и тот же объект задачи. Поэтому
внешний hold-out, подготовка признаков и набор метрик для них гарантированно
совпадают.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from mlcourse.tasks.splits import split_holdout


class Task(ABC):
    """Базовая задача машинного обучения."""

    name: str
    target: str
    kind: str  # binary | multiclass | regression
    stratified: bool
    metric_keys: tuple[str, ...]
    scoring: str

    @abstractmethod
    def load_labeled(self) -> pd.DataFrame:
        """Размеченные данные из train-части."""

    def load_unlabeled_test(self) -> pd.DataFrame | None:
        """Неразмеченная Kaggle test-часть, если она есть."""
        return None

    def feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Признаки без целевой колонки."""
        return frame.drop(columns=[self.target], errors="ignore")

    def split_holdout(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return split_holdout(
            frame,
            self.target,
            test_size=test_size,
            random_state=random_state,
            stratified=self.stratified,
        )

    def split_train_validation_holdout(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = 0.2,
        validation_size: float = 0.2,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train, holdout = self.split_holdout(
            frame, test_size=test_size, random_state=random_state
        )
        train, validation = self.split_holdout(
            train, test_size=validation_size, random_state=random_state
        )
        return train, validation, holdout

    def cv(self, random_state: int, n_splits: int = 5):
        splitter = StratifiedKFold if self.stratified else KFold
        return splitter(n_splits=n_splits, shuffle=True, random_state=random_state)

    def transform_target(self, y: pd.Series):
        """Переход к шкале, в которой обучается модель."""
        return y

    def inverse_target(self, predictions):
        """Возврат предсказаний в исходные единицы."""
        return predictions

    @abstractmethod
    def build_preprocessor(self, protocol: str = "final", *, seed: int = 42):
        """sklearn-трансформер, обучаемый только на train (и на train каждого фолда)."""

    @abstractmethod
    def metrics(self, y_true, y_pred, y_prob=None) -> dict[str, float | None]:
        """Метрики в исходных единицах таргета."""

    def data_files(self) -> list[Path]:
        """Файлы исходных данных для отпечатка в manifest."""
        return []

    def make_submission(self, raw_test: pd.DataFrame, predictions) -> pd.DataFrame | None:
        """Формат submission для Kaggle, если применимо."""
        return None

    def metadata(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "target": self.target,
            "kind": self.kind,
            "stratified": self.stratified,
        }
