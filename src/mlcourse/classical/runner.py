"""Общий runner классических моделей."""

from __future__ import annotations

from time import perf_counter
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from mlcourse.classical.specs import ModelSpec, get_spec, specs_for
from mlcourse.experiments.store import (
    Run,
    create_run,
    fail_run,
    finish_run,
    save_split,
)
from mlcourse.paths import ARTIFACTS
from mlcourse.tasks import Task, get_task


def build_pipeline(task: Task, spec: ModelSpec, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", task.build_preprocessor(spec.protocol, seed=seed)),
            ("model", spec.estimator(seed)),
        ]
    )


def _predict(task: Task, estimator, X) -> tuple[np.ndarray, np.ndarray | None]:
    raw_predictions = estimator.predict(X)
    if task.kind == "regression":
        return np.asarray(task.inverse_target(raw_predictions)), None

    predictions = np.asarray(raw_predictions).ravel()
    probabilities = None
    if hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(X))
        if task.kind == "binary":
            probabilities = probabilities[:, 1]
    return predictions, probabilities


def _save_predictions(path, y_true, y_pred, y_prob, task: Task) -> None:
    payload = {"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.ndim == 1:
            payload["y_prob"] = y_prob
        else:
            for index in range(y_prob.shape[1]):
                payload[f"y_prob_{index}"] = y_prob[:, index]
    pd.DataFrame(payload).to_csv(path, index=False)


def run_model(
    task_name: str,
    model_name: str,
    *,
    seed: int = 42,
    test_size: float = 0.2,
    n_jobs: int = -1,
    cv_splits: int = 5,
    root=ARTIFACTS,
) -> Run:
    """Обучить одну классическую модель, сохранить артефакты и вернуть Run."""
    task = get_task(task_name)
    spec = get_spec(task_name, model_name)
    started = perf_counter()
    config = {
        "task": task.name,
        "family": "classical",
        "model": spec.name,
        "protocol": spec.protocol,
        "seed": seed,
        "test_size": test_size,
        "n_jobs": n_jobs,
        "cv_splits": cv_splits,
        "scoring": task.scoring,
        "grid": spec.grid,
        "estimator": type(spec.estimator(seed)).__name__,
    }
    run = create_run(
        task.name,
        "classical",
        spec.name,
        config,
        root=root,
        data_files=task.data_files(),
    )
    try:
        frame = task.load_labeled()
        train_df, test_df = task.split_holdout(
            frame, test_size=test_size, random_state=seed
        )
        save_split(
            run,
            {
                "train": train_df.index.tolist(),
                "test": test_df.index.tolist(),
            },
        )

        X_train = task.feature_frame(train_df)
        y_train = train_df[task.target]
        X_test = task.feature_frame(test_df)
        y_test = test_df[task.target]

        y_train_model = task.transform_target(y_train)
        pipeline = build_pipeline(task, spec, seed)
        estimator = pipeline
        search = None
        if spec.grid:
            search = GridSearchCV(
                pipeline,
                spec.grid,
                scoring=task.scoring,
                cv=task.cv(seed, n_splits=cv_splits),
                n_jobs=n_jobs,
            )
            search.fit(X_train, y_train_model)
            estimator = search.best_estimator_
        else:
            estimator.fit(X_train, y_train_model)

        train_pred, train_prob = _predict(task, estimator, X_train)
        test_pred, test_prob = _predict(task, estimator, X_test)
        metrics = {
            "train": task.metrics(y_train, train_pred, train_prob),
            "validation": None,
            "test": task.metrics(y_test, test_pred, test_prob),
            "cv": None
            if search is None
            else {
                "scoring": search.scoring,
                "best_score": float(search.best_score_),
                "best_params": search.best_params_,
                "n_splits": cv_splits,
            },
        }

        joblib.dump(estimator, run.path("model.joblib"))
        _save_predictions(run.path("predictions.csv"), y_test, test_pred, test_prob, task)

        unlabeled = task.load_unlabeled_test()
        if unlabeled is not None:
            raw_pred, _ = _predict(task, estimator, task.feature_frame(unlabeled))
            submission = task.make_submission(unlabeled, raw_pred)
            if submission is not None:
                submission.to_csv(run.path("submission.csv"), index=False)

        finish_run(run, metrics, elapsed_seconds=perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - фиксируем причину в manifest
        fail_run(run, f"{type(exc).__name__}: {exc}")
        raise

    score = metrics["test"][task.metric_keys[0]]
    print(f"{task.name}/{spec.name}: test {task.metric_keys[0]}={score:.4f}; artifacts: {run.directory}")
    return run


def run_models(
    task_name: str,
    model_names: Iterable[str] | None = None,
    *,
    seed: int = 42,
    test_size: float = 0.2,
    n_jobs: int = -1,
    cv_splits: int = 5,
    root=ARTIFACTS,
) -> list[Run]:
    names = list(model_names) if model_names is not None else list(specs_for(task_name))
    return [
        run_model(
            task_name,
            name,
            seed=seed,
            test_size=test_size,
            n_jobs=n_jobs,
            cv_splits=cv_splits,
            root=root,
        )
        for name in names
    ]
