"""Классические модели: спецификации и общий runner."""

from mlcourse.classical.runner import build_pipeline, run_model, run_models
from mlcourse.classical.specs import ModelSpec, get_spec, specs_for

__all__ = [
    "ModelSpec",
    "build_pipeline",
    "get_spec",
    "run_model",
    "run_models",
    "specs_for",
]
