"""Сборка лидерборда из единого хранилища запусков."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from mlcourse.experiments.store import Run, completed_runs, load_metrics
from mlcourse.paths import ARTIFACTS, REPORTS
from mlcourse.tasks import get_task


def _config(run: Run) -> dict[str, Any]:
    return json.loads(run.path("config.json").read_text(encoding="utf-8"))


def latest_runs(root=ARTIFACTS) -> list[Run]:
    """Последний завершённый запуск для каждой комбинации задачи/семейства/модели/протокола/seed."""
    latest: dict[tuple, Run] = {}
    for run in completed_runs(root):
        config = _config(run)
        key = (
            run.task,
            run.family,
            run.model,
            config.get("protocol", "final"),
            config.get("seed", 42),
        )
        latest[key] = run
    return sorted(latest.values(), key=lambda run: (run.task, run.family, run.model))


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_leaderboard(root=ARTIFACTS, output_dir=REPORTS) -> list[Path]:
    """Сгенерировать reports/<task>/leaderboard.md для задач с завершёнными запусками."""
    runs_by_task: dict[str, list[Run]] = defaultdict(list)
    for run in latest_runs(root):
        runs_by_task[run.task].append(run)

    output_dir = Path(output_dir)
    written: list[Path] = []
    for task_name in sorted(runs_by_task):
        task = get_task(task_name)
        groups: dict[tuple[str, int], list[Run]] = defaultdict(list)
        for run in runs_by_task[task_name]:
            config = _config(run)
            groups[(config.get("protocol", "final"), config.get("seed", 42))].append(run)

        lines = [
            f"# Лидерборд: {task_name}",
            "",
            "Отчёт сгенерирован из `artifacts/` командой `scripts/compare.py`. "
            "Сравнивать строки имеет смысл только внутри одной пары "
            "`protocol`/`seed`: у разных протоколов разная предобработка.",
            "",
        ]
        for (protocol, seed), runs in sorted(groups.items()):
            lines.append(f"## protocol `{protocol}`, seed `{seed}`")
            lines.append("")
            lines.append(
                "| Семейство | Модель | "
                + " | ".join(task.metric_keys)
                + " | run_id |"
            )
            lines.append("|---|---|" + "---:|" * len(task.metric_keys) + "---|")
            for run in sorted(runs, key=lambda item: (item.family, item.model)):
                metrics = load_metrics(run)["metrics"]["test"]
                values = [_format_value(metrics.get(key)) for key in task.metric_keys]
                lines.append(
                    f"| {run.family} | {run.model} | "
                    + " | ".join(values)
                    + f" | `{run.run_id}` |"
                )
            lines.append("")
        path = output_dir / task_name / "leaderboard.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        written.append(path)
    return written
