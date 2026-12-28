"""Запуск MLP-экспериментов через общий trainer и единое хранилище."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from mlcourse.deep.models import build_mlp
from mlcourse.deep.trainer import train_model
from mlcourse.experiments.store import (
    Run,
    create_run,
    fail_run,
    finish_run,
    save_split,
)
from mlcourse.paths import ARTIFACTS
from mlcourse.tasks import Task, get_task


def _dense(values):
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def _target_values(task: Task, y) -> np.ndarray:
    values = task.transform_target(y)
    if isinstance(values, pd.Series):
        values = values.to_numpy()
    return np.asarray(values)


def _tensor_x(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x, dtype=np.float32))


def _tensor_y(y, task: Task) -> torch.Tensor:
    dtype = torch.long if task.kind == "multiclass" else torch.float32
    return torch.tensor(np.asarray(y), dtype=dtype)


def _make_optimizer(config: dict[str, Any], model):
    learning_rate = float(config.get("learning_rate", 0.01))
    name = str(config.get("optimizer", "adam")).lower()
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=float(config.get("momentum", 0.0)),
        )
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Неизвестный optimizer: {name!r}")


def _make_criterion(task: Task):
    if task.kind == "multiclass":
        return torch.nn.CrossEntropyLoss()
    if task.kind == "binary":
        return torch.nn.BCEWithLogitsLoss()
    return torch.nn.MSELoss()


def _predict_split(task: Task, model, X, y_original, y_model, criterion, target_scaler):
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        loss = float(criterion(outputs, y_model).item())
    if task.kind == "regression":
        model_predictions = outputs.cpu().numpy()
        if target_scaler is not None:
            model_predictions = target_scaler.inverse_transform(
                np.asarray(model_predictions).reshape(-1, 1)
            ).ravel()
        predictions = task.inverse_target(model_predictions)
        probabilities = None
    elif task.kind == "binary":
        probabilities = torch.sigmoid(outputs).cpu().numpy()
        predictions = (probabilities >= 0.5).astype(int)
    else:
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        predictions = probabilities.argmax(axis=1)
    metrics = task.metrics(y_original, predictions, probabilities)
    metrics["loss"] = loss
    return predictions, probabilities, metrics


def _save_predictions(path, y_true, y_pred, y_prob) -> None:
    payload = {"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.ndim == 1:
            payload["y_prob"] = y_prob
        else:
            for index in range(y_prob.shape[1]):
                payload[f"y_prob_{index}"] = y_prob[:, index]
    pd.DataFrame(payload).to_csv(path, index=False)


def run_deep(
    task_name: str,
    config: dict[str, Any],
    *,
    root=ARTIFACTS,
) -> Run:
    """Обучить MLP по конфигу, сохранить модель/историю/метрики."""
    task = get_task(task_name)
    seed = int(config.get("seed", 42))
    test_size = float(config.get("test_size", 0.2))
    validation_size = float(config.get("validation_size", 0.2))
    protocol = str(config.get("protocol", "final"))
    model_name = str(config.get("model", "mlp"))
    hidden_sizes = list(config.get("hidden_sizes", [16, 8]))
    dropout = float(config.get("dropout", 0.0))
    max_epochs = int(config.get("max_epochs", 500))
    patience_train = int(config.get("patience_train", 50))
    patience_val = int(config.get("patience_val", 40))
    min_delta = float(config.get("min_delta", 0.0001))
    standardize_target = bool(config.get("standardize_target", False))

    started = perf_counter()
    run_config = dict(config)
    run_config.update(
        {
            "task": task.name,
            "family": "deep",
            "model": model_name,
            "protocol": protocol,
            "seed": seed,
            "test_size": test_size,
            "validation_size": validation_size,
        }
    )
    run = create_run(
        task.name,
        "deep",
        model_name,
        run_config,
        root=root,
        data_files=task.data_files(),
    )
    try:
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        frame = task.load_labeled()
        train_df, validation_df, test_df = task.split_train_validation_holdout(
            frame,
            test_size=test_size,
            validation_size=validation_size,
            random_state=seed,
        )
        save_split(
            run,
            {
                "train": train_df.index.tolist(),
                "validation": validation_df.index.tolist(),
                "test": test_df.index.tolist(),
            },
        )

        X_train_raw = task.feature_frame(train_df)
        X_validation_raw = task.feature_frame(validation_df)
        X_test_raw = task.feature_frame(test_df)
        y_train_original = train_df[task.target]
        y_validation_original = validation_df[task.target]
        y_test_original = test_df[task.target]
        y_train = _target_values(task, y_train_original)
        y_validation = _target_values(task, y_validation_original)
        y_test = _target_values(task, y_test_original)

        preprocessor = task.build_preprocessor(protocol, seed=seed)
        X_train = _dense(preprocessor.fit_transform(X_train_raw, y_train))
        X_validation = _dense(preprocessor.transform(X_validation_raw))
        X_test = _dense(preprocessor.transform(X_test_raw))

        target_scaler = None
        if task.kind == "regression" and standardize_target:
            target_scaler = StandardScaler()
            y_train = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
            y_validation = target_scaler.transform(
                y_validation.reshape(-1, 1)
            ).ravel()
            y_test = target_scaler.transform(y_test.reshape(-1, 1)).ravel()

        X_train_tensor = _tensor_x(X_train)
        X_validation_tensor = _tensor_x(X_validation)
        X_test_tensor = _tensor_x(X_test)
        y_train_tensor = _tensor_y(y_train, task)
        y_validation_tensor = _tensor_y(y_validation, task)
        y_test_tensor = _tensor_y(y_test, task)

        output_size = 3 if task.kind == "multiclass" else 1
        model = build_mlp(
            X_train.shape[1],
            hidden_sizes,
            output_size=output_size,
            dropout=dropout,
        )
        optimizer = _make_optimizer(config, model)
        criterion = _make_criterion(task)
        outcome = train_model(
            model,
            optimizer,
            criterion,
            X_train_tensor,
            y_train_tensor,
            X_validation_tensor,
            y_validation_tensor,
            kind=task.kind,
            max_epochs=max_epochs,
            patience_train=patience_train,
            patience_val=patience_val,
            min_delta=min_delta,
            verbose=bool(config.get("verbose", False)),
        )

        metrics = {"train": None, "validation": None, "test": None, "cv": None}
        for name, X, y_original, y_model in (
            ("train", X_train_tensor, y_train_original, y_train_tensor),
            ("validation", X_validation_tensor, y_validation_original, y_validation_tensor),
            ("test", X_test_tensor, y_test_original, y_test_tensor),
        ):
            predictions, probabilities, split_metrics = _predict_split(
                task,
                model,
                X,
                y_original,
                y_model,
                criterion,
                target_scaler,
            )
            metrics[name] = split_metrics
            if name == "test":
                _save_predictions(
                    run.path("predictions.csv"),
                    y_original,
                    predictions,
                    probabilities,
                )

        training = {
            "architecture": [int(X_train.shape[1]), *hidden_sizes, output_size],
            "dropout": dropout,
            "optimizer": str(config.get("optimizer", "adam")).lower(),
            "learning_rate": float(config.get("learning_rate", 0.01)),
            "max_epochs": max_epochs,
            "best_epoch": outcome.best_epoch,
            "stopped_epoch": outcome.stopped_epoch,
            "stop_reason": outcome.stop_reason,
            "best_val_loss": float(outcome.best_val_loss),
            "patience_train": patience_train,
            "patience_val": patience_val,
            "min_delta": min_delta,
            "protocol": protocol,
            "standardize_target": standardize_target,
        }
        if str(config.get("optimizer", "adam")).lower() == "sgd":
            training["momentum"] = float(config.get("momentum", 0.0))
        else:
            training["weight_decay"] = float(config.get("weight_decay", 0.0))
        if task.kind == "binary":
            training["threshold"] = 0.5
        if task.kind == "regression":
            training["target_transform"] = "log1p"
        metrics["training"] = training

        torch.save(model.state_dict(), run.path("model.pt"))
        joblib.dump(preprocessor, run.path("preprocessor.joblib"))
        if target_scaler is not None:
            joblib.dump(target_scaler, run.path("target_scaler.joblib"))
        pd.DataFrame(outcome.history).to_csv(run.path("history.csv"), index=False)

        finish_run(run, metrics, elapsed_seconds=perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - фиксируем причину в manifest
        fail_run(run, f"{type(exc).__name__}: {exc}")
        raise

    metric_name = task.metric_keys[0]
    print(
        f"{task.name}/{model_name}: test {metric_name}="
        f"{metrics['test'][metric_name]:.4f}; artifacts: {run.directory}"
    )
    return run
