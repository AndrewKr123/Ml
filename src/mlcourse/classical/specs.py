"""Декларативные описания классических моделей.

Добавление новой модели — это одна запись `ModelSpec`: фабрика estimator-а,
сетка гиперпараметров и протокол preprocessing. Отдельные функции обучения для
каждой модели или каждой задачи не нужны.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Callable[[int], Any]
    grid: dict[str, list[Any]] | None = None
    protocol: str = "final"


C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
ALPHA_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300]

TREE_CLASSIFICATION_GRID = {
    "model__criterion": ["gini", "entropy"],
    "model__max_depth": [2, 3, 4, 5, 6, 7, 8, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__class_weight": [None, "balanced"],
}
SVM_RBF_GRID = {
    "model__C": C_GRID,
    "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
}
RF_CLASSIFICATION_GRID = {
    "model__max_depth": [None, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.8],
}
KNN_GRID = {
    "model__n_neighbors": [3, 5, 7, 11, 15, 21],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
}
XGBOOST_GRID = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.03, 0.1],
    "model__subsample": [0.8, 1.0],
}
CATBOOST_GRID = {
    "model__iterations": [150, 300],
    "model__depth": [3, 5, 7],
    "model__learning_rate": [0.03, 0.1],
    "model__l2_leaf_reg": [3, 7],
}
TREE_REGRESSION_GRID = {
    "model__max_depth": [2, 3, 4, 5, 6, 7, 8, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
}
LIGHTGBM_GRID = {
    "model__n_estimators": [200, 500],
    "model__learning_rate": [0.03, 0.07],
    "model__num_leaves": [15, 31],
    "model__max_depth": [-1, 6],
    "model__min_child_samples": [10, 20],
}
RF_REGRESSION_GRID = {
    "model__max_depth": [None, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.5, 1.0],
}


def _logistic(seed: int) -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=seed)


def _svm_linear(seed: int) -> SVC:
    return SVC(kernel="linear", probability=True, random_state=seed)


def _svm_rbf(seed: int) -> SVC:
    return SVC(kernel="rbf", probability=True, random_state=seed)


def _tree(seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=seed)


def _xgb_iris(seed: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=1,
    )


def _forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)


def _catboost(seed: int):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        allow_writing_files=False,
        random_seed=seed,
        thread_count=1,
    )


def _knn(seed: int) -> KNeighborsClassifier:
    return KNeighborsClassifier(n_jobs=1)


def _lightgbm(seed: int):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        objective="regression",
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )


def _classification_specs(
    *,
    baseline_protocol: str,
    include_catboost: bool = False,
    include_xgboost: bool = False,
) -> dict[str, ModelSpec]:
    specs = {
        "baseline": ModelSpec(
            "baseline",
            _logistic,
            None,
            protocol=baseline_protocol,
        ),
        "logistic": ModelSpec("logistic", _logistic, {"model__C": C_GRID}),
        "svm_linear": ModelSpec(
            "svm_linear", _svm_linear, {"model__C": C_GRID}
        ),
        "svm_rbf": ModelSpec("svm_rbf", _svm_rbf, SVM_RBF_GRID),
        "decision_tree": ModelSpec(
            "decision_tree", _tree, TREE_CLASSIFICATION_GRID
        ),
        "random_forest": ModelSpec("random_forest", _forest, RF_CLASSIFICATION_GRID),
        "knn": ModelSpec("knn", _knn, KNN_GRID),
    }
    if include_xgboost:
        specs["xgboost"] = ModelSpec("xgboost", _xgb_iris, XGBOOST_GRID)
    if include_catboost:
        specs["catboost"] = ModelSpec("catboost", _catboost, CATBOOST_GRID)
    return specs


def _regression_specs() -> dict[str, ModelSpec]:
    return {
        "baseline": ModelSpec(
            "baseline",
            lambda seed: LinearRegression(),
            None,
            protocol="baseline",
        ),
        "ridge": ModelSpec(
            "ridge",
            lambda seed: Ridge(random_state=seed),
            {"model__alpha": ALPHA_GRID},
        ),
        "decision_tree": ModelSpec(
            "decision_tree",
            lambda seed: DecisionTreeRegressor(random_state=seed),
            TREE_REGRESSION_GRID,
        ),
        "lightgbm": ModelSpec("lightgbm", _lightgbm, LIGHTGBM_GRID),
        "random_forest": ModelSpec(
            "random_forest",
            lambda seed: RandomForestRegressor(
                n_estimators=200, random_state=seed, n_jobs=1
            ),
            RF_REGRESSION_GRID,
        ),
        "knn": ModelSpec(
            "knn",
            lambda seed: KNeighborsRegressor(n_jobs=1),
            KNN_GRID,
        ),
    }


def specs_for(task_name: str) -> dict[str, ModelSpec]:
    if task_name == "iris":
        return _classification_specs(
            baseline_protocol="final", include_xgboost=True
        )
    if task_name == "titanic":
        return _classification_specs(
            baseline_protocol="baseline", include_catboost=True
        )
    if task_name == "house_prices":
        return _regression_specs()
    raise ValueError(f"Нет спецификаций классических моделей для задачи {task_name!r}")


def get_spec(task_name: str, model_name: str) -> ModelSpec:
    specs = specs_for(task_name)
    try:
        return specs[model_name]
    except KeyError as exc:
        available = ", ".join(sorted(specs))
        raise ValueError(
            f"Модель {model_name!r} недоступна для {task_name}; есть: {available}"
        ) from exc
