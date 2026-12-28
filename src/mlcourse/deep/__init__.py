"""Глубокое обучение: модели, trainer и запуск экспериментов."""

from mlcourse.deep.models import MLP, build_mlp
from mlcourse.deep.runner import run_deep
from mlcourse.deep.trainer import TrainingOutcome, train_model

__all__ = ["MLP", "TrainingOutcome", "build_mlp", "run_deep", "train_model"]
