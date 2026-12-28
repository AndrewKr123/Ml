"""CLI учебного проекта: обучение и сборка лидерборда."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlcourse.paths import ARTIFACTS, CONFIGS, REPORTS


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pick(value, fallback):
    return fallback if value is None else value


def _train_classical(args) -> int:
    from mlcourse.classical.runner import run_models, specs_for
    from mlcourse.classical.specs import get_spec

    config = _load_json(Path(args.config)) if args.config else {}
    task_name = args.task or config.get("task")
    if not task_name:
        raise SystemExit("Укажите --task или task в конфиге")

    models = config.get("models")
    if args.models is not None:
        models = None if args.models == "all" else [
            item.strip() for item in args.models.split(",") if item.strip()
        ]
    if models is None:
        models = list(specs_for(task_name))
    for model in models:
        get_spec(task_name, model)

    seed = _pick(args.seed, config.get("seed", 42))
    test_size = _pick(args.test_size, config.get("test_size", 0.2))
    n_jobs = _pick(args.n_jobs, config.get("n_jobs", -1))
    cv_splits = _pick(args.cv_splits, config.get("cv_splits", 5))
    print(
        f"Классика: {task_name}, модели={', '.join(models)}, seed={seed}"
    )
    runs = run_models(
        task_name,
        models,
        seed=seed,
        test_size=test_size,
        n_jobs=n_jobs,
        cv_splits=cv_splits,
    )
    print(f"Готово: {len(runs)} запусков")
    return 0


def _train_deep(args) -> int:
    from mlcourse.deep.runner import run_deep

    if args.config:
        config_path = Path(args.config)
    elif args.task:
        config_path = CONFIGS / "deep" / f"{args.task}.json"
    else:
        raise SystemExit("Укажите --task или --config")
    config = _load_json(config_path)
    task_name = args.task or config.get("task")
    if not task_name:
        raise SystemExit("В конфиге нет task")
    if args.seed is not None:
        config["seed"] = args.seed
    if args.test_size is not None:
        config["test_size"] = args.test_size
    if args.verbose:
        config["verbose"] = True
    print(f"Deep: {task_name}, config={config_path}")
    run = run_deep(task_name, config)
    print(f"Готово: {run.directory}")
    return 0


def _train(args) -> int:
    if args.family == "classical":
        return _train_classical(args)
    return _train_deep(args)


def _compare(args) -> int:
    from mlcourse.experiments.report import build_leaderboard

    paths = build_leaderboard(
        root=Path(args.root) if args.root else ARTIFACTS,
        output_dir=Path(args.output_dir) if args.output_dir else REPORTS,
    )
    if not paths:
        print("Завершённых запусков пока нет.")
    for path in paths:
        print(f"Отчёт: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="обучить модели")
    train.add_argument("--task", choices=["iris", "titanic", "house_prices"])
    train.add_argument("--family", choices=["classical", "deep"], default="classical")
    train.add_argument("--config", help="путь к JSON-конфигу")
    train.add_argument(
        "--models",
        help="для классики: all или список через запятую; по умолчанию all",
    )
    train.add_argument("--seed", type=int)
    train.add_argument("--test-size", type=float)
    train.add_argument("--n-jobs", type=int)
    train.add_argument("--cv-splits", type=int)
    train.add_argument("--verbose", action="store_true")
    train.set_defaults(func=_train)

    compare = subparsers.add_parser("compare", help="собрать reports/<task>/leaderboard.md")
    compare.add_argument("--root", help="каталог artifacts")
    compare.add_argument("--output-dir", help="куда писать отчёты")
    compare.set_defaults(func=_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
