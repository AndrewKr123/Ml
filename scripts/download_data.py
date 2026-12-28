"""Скачивает учебные датасеты в единый каталог data/.

Подготовка Kaggle API:
1. https://www.kaggle.com/settings -> API -> Create New Token.
2. Положить kaggle.json в ~/.kaggle/kaggle.json, chmod 600.
3. Принять правила соревнований Titanic и House Prices.

MNIST скачивается через torchvision, если он установлен. Для этого нужен
torchvision (опциональная часть deep-зависимостей).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from mlcourse.paths import DATA

COMPETITIONS = {
    "titanic": {
        "slug": "titanic",
        "dest": DATA / "titanic" / "raw",
        "expected_files": ["train.csv", "test.csv", "gender_submission.csv"],
    },
    "house_prices": {
        "slug": "house-prices-advanced-regression-techniques",
        "dest": DATA / "house_prices" / "raw",
        "expected_files": ["train.csv", "test.csv", "data_description.txt", "sample_submission.csv"],
    },
}
MNIST_ROOT = DATA / "mnist"
MNIST_FILES = [
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
]


def already_downloaded(files: list[Path]) -> bool:
    return all(path.exists() for path in files)


def download_competition(config: dict, force: bool) -> None:
    slug, dest = config["slug"], Path(config["dest"])
    expected = [dest / name for name in config["expected_files"]]
    if already_downloaded(expected) and not force:
        print(f"[{slug}] файлы уже на месте в {dest}/, пропускаю (--force для перекачивания).")
        return

    from kaggle.api.kaggle_api_extended import KaggleApi

    dest.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    print(f"[{slug}] скачиваю в {dest}/ ...")
    api.competition_download_files(slug, path=str(dest))
    archive = dest / f"{slug}.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(dest)
        archive.unlink()
    print(f"[{slug}] готово.")


def download_mnist(force: bool) -> None:
    raw_dir = MNIST_ROOT / "MNIST" / "raw"
    expected = [raw_dir / name for name in MNIST_FILES]
    if already_downloaded(expected) and not force:
        print(f"[mnist] файлы уже на месте в {raw_dir}/, пропускаю (--force для перекачивания).")
        return
    try:
        from torchvision.datasets import MNIST
    except ImportError:
        print(
            "[mnist] torchvision не установлен. Установите deep-зависимости "
            "или скачайте MNIST в data/mnist/MNIST/raw."
        )
        return
    for train in (True, False):
        MNIST(root=str(MNIST_ROOT), train=train, download=True)
    print(f"[mnist] готово: {raw_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--force", action="store_true", help="перекачать датасеты")
    parser.add_argument("--skip-mnist", action="store_true", help="не скачивать MNIST")
    args = parser.parse_args()
    for config in COMPETITIONS.values():
        download_competition(config, force=args.force)
    if not args.skip_mnist:
        download_mnist(force=args.force)


if __name__ == "__main__":
    main()
