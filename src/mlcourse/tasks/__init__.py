"""Реестр учебных задач."""

from __future__ import annotations

from mlcourse.tasks.base import Task
from mlcourse.tasks.house_prices import HousePricesTask
from mlcourse.tasks.iris import IrisTask
from mlcourse.tasks.titanic import TitanicTask

_TASKS: dict[str, Task] = {
    "iris": IrisTask(),
    "titanic": TitanicTask(),
    "house_prices": HousePricesTask(),
}


def get_task(name: str) -> Task:
    try:
        return _TASKS[name]
    except KeyError as exc:
        available = ", ".join(sorted(_TASKS))
        raise ValueError(f"Неизвестная задача {name!r}; доступны: {available}") from exc


def task_names() -> tuple[str, ...]:
    return tuple(_TASKS)


__all__ = ["Task", "get_task", "task_names"]
