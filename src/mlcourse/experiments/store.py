"""Единое хранилище запусков экспериментов."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from mlcourse.paths import ARTIFACTS, ROOT

SCHEMA_VERSION = 1

PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "statsmodels",
    "joblib",
    "xgboost",
    "lightgbm",
    "catboost",
    "torch",
)


@dataclass(frozen=True)
class Run:
    """Каталог одного запуска."""

    directory: Path
    task: str
    family: str
    model: str
    run_id: str

    def path(self, *parts: str) -> Path:
        return self.directory.joinpath(*parts)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _versions() -> dict[str, str]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def _git_info() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _fingerprint(files: Iterable[Path] | None) -> dict[str, str]:
    result = {}
    for file in files or ():
        path = Path(file)
        if not path.exists() or not path.is_file():
            continue
        try:
            key = str(path.resolve().relative_to(ROOT))
        except ValueError:
            key = str(path.resolve())
        result[key] = sha256(path.read_bytes()).hexdigest()
    return result


def save_json(payload: Any, path: Path, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=indent, allow_nan=False)
        file.write("\n")
    return path


def create_run(
    task: str,
    family: str,
    model: str,
    config: dict[str, Any],
    *,
    root: Path | str = ARTIFACTS,
    data_files: Iterable[Path] | None = None,
    command: str | None = None,
) -> Run:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    directory = Path(root) / task / family / model / run_id
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "family": family,
        "model": model,
        "run_id": run_id,
        "created_at": _now(),
        "time_zone": "UTC",
        "status": "running",
        "git": _git_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": _versions(),
        "command": command or " ".join(sys.argv),
        "data_files": _fingerprint(data_files),
    }
    save_json(config, directory / "config.json")
    save_json(manifest, directory / "manifest.json")
    return Run(directory, task, family, model, run_id)


def save_split(run: Run, split: dict[str, list[int]]) -> Path:
    return save_json(split, run.path("split.json"))


def finish_run(
    run: Run,
    metrics: dict[str, Any],
    *,
    elapsed_seconds: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    save_json(
        {
            "schema_version": SCHEMA_VERSION,
            "task": run.task,
            "family": run.family,
            "model": run.model,
            "metrics": metrics,
            "elapsed_seconds": elapsed_seconds,
        },
        run.path("metrics.json"),
    )
    manifest = json.loads(run.path("manifest.json").read_text(encoding="utf-8"))
    manifest["status"] = "completed"
    manifest["finished_at"] = _now()
    manifest["elapsed_seconds"] = elapsed_seconds
    if extra:
        manifest.update(extra)
    return save_json(manifest, run.path("manifest.json"))


def fail_run(run: Run, error: str) -> Path:
    manifest = json.loads(run.path("manifest.json").read_text(encoding="utf-8"))
    manifest["status"] = "failed"
    manifest["finished_at"] = _now()
    manifest["error"] = error
    return save_json(manifest, run.path("manifest.json"))


def load_manifest(run: Run | Path) -> dict[str, Any]:
    directory = run.directory if isinstance(run, Run) else Path(run)
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def load_metrics(run: Run | Path) -> dict[str, Any]:
    directory = run.directory if isinstance(run, Run) else Path(run)
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def iter_runs(root: Path | str = ARTIFACTS) -> list[Run]:
    """Все запуски в хранилище, отсортированные по времени создания."""
    root = Path(root)
    runs: list[Run] = []
    for manifest_path in root.rglob("manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("schema_version") != SCHEMA_VERSION:
            continue
        runs.append(
            Run(
                manifest_path.parent,
                manifest["task"],
                manifest["family"],
                manifest["model"],
                manifest["run_id"],
            )
        )
    return sorted(runs, key=lambda run: load_manifest(run).get("created_at", ""))


def completed_runs(root: Path | str = ARTIFACTS) -> list[Run]:
    return [run for run in iter_runs(root) if load_manifest(run).get("status") == "completed"]
