"""Пути проекта, не зависящие от текущего каталога запуска."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ML_DATA_DIR", ROOT / "data")).expanduser().resolve()
ARTIFACTS = Path(os.environ.get("ML_ARTIFACTS_DIR", ROOT / "artifacts")).expanduser().resolve()
REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs"


def data_dir(*parts: str) -> Path:
    """Каталог внутри data/ (создаётся при необходимости)."""
    path = DATA.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
