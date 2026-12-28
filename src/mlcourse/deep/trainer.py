"""Один цикл обучения с early stopping для всех глубоких задач."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch


@dataclass
class TrainingOutcome:
    history: list[dict]
    best_state: dict[str, torch.Tensor]
    best_epoch: int
    stopped_epoch: int
    stop_reason: str
    best_val_loss: float


@torch.no_grad()
def evaluate_loss(model, X, y, criterion, kind: str):
    model.eval()
    logits = model(X)
    loss = criterion(logits, y).item()
    accuracy = None
    if kind in {"binary", "multiclass"}:
        predictions = (
            (torch.sigmoid(logits) >= 0.5).long()
            if kind == "binary"
            else logits.argmax(dim=1)
        )
        accuracy = float((predictions == y.long()).float().mean().item())
    return loss, accuracy


def train_model(
    model,
    optimizer,
    criterion,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    kind: str,
    max_epochs: int,
    patience_train: int,
    patience_val: int,
    min_delta: float,
    verbose: bool = False,
) -> TrainingOutcome:
    """Полный batch-цикл обучения с early stopping.

    Лучшие веса выбираются по минимальному validation loss. Train и validation
    используются для early stopping; test в цикле не участвует.
    """
    model.train()
    best_val_loss = float("inf")
    train_reference = float("inf")
    val_reference = float("inf")
    wait_train = 0
    wait_val = 0
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    history: list[dict] = []
    stop_reason = "Достигнут лимит эпох"
    stopped_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        train_loss, train_accuracy = evaluate_loss(model, X_train, y_train, criterion, kind)
        val_loss, val_accuracy = evaluate_loss(model, X_val, y_val, criterion, kind)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        if train_accuracy is not None:
            record["train_accuracy"] = train_accuracy
        if val_accuracy is not None:
            record["val_accuracy"] = val_accuracy
        history.append(record)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        if train_loss < train_reference - min_delta:
            train_reference = train_loss
            wait_train = 0
        else:
            wait_train += 1
        if val_loss < val_reference - min_delta:
            val_reference = val_loss
            wait_val = 0
        else:
            wait_val += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"Epoch {epoch:4d} | train {train_loss:.6f} | "
                f"validation {val_loss:.6f}"
            )
        if wait_train >= patience_train or wait_val >= patience_val:
            reasons = []
            if wait_train >= patience_train:
                reasons.append("train loss не улучшается")
            if wait_val >= patience_val:
                reasons.append("validation loss не улучшается")
            stop_reason = "; ".join(reasons)
            stopped_epoch = epoch
            break
        stopped_epoch = epoch

    model.load_state_dict(best_state)
    model.eval()
    return TrainingOutcome(
        history=history,
        best_state=best_state,
        best_epoch=best_epoch,
        stopped_epoch=stopped_epoch,
        stop_reason=stop_reason,
        best_val_loss=best_val_loss,
    )
