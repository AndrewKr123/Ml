# Классическое и глубокое машинное обучение

Учебный проект по машинному обучению. Три задачи:

- **Titanic** — бинарная классификация;
- **Iris** — многоклассовая классификация;
- **House Prices** — регрессия.

Классические алгоритмы и нейросети используют один и тот же слой задач: одинаковые
train/test-разбиения, подготовку признаков и метрики. Глубокое обучение вынесено
в отдельный пакет и запускается теми же скриптами, что и классика.

## Структура

```text
src/mlcourse/
├── tasks/          данные, split, preprocessing, метрики (общие для всех моделей)
├── classical/      спецификации моделей + один общий runner
├── deep/           MLP, trainer, early stopping, checkpoint
├── evaluation/     метрики и графики
├── experiments/    единое хранилище запусков и лидерборд
├── paths.py        ROOT, DATA, ARTIFACTS, CONFIGS
└── cli.py          команды train / compare
scripts/            тонкие обёртки CLI и скачивание данных
configs/            конфиги экспериментов
notebooks/          EDA, эксперименты, демонстрации deep
tutorials/          учебные материалы (могут реализовывать алгоритмы с нуля)
questions/          вопросы к собеседованиям
reports/            лидерборд и исторические отчёты
tests/              unit- и smoke-тесты
data/               локальные данные, НЕ в Git
artifacts/          результаты запусков, НЕ в Git
```

Подробнее: [архитектура](docs/architecture.md), [методика](docs/methodology.md),
[правила для ноутбуков](docs/notebook-policy.md), [история изменений](docs/migration.md).

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .

# Необязательно: PyTorch и torchvision для CPU
python -m pip install -r requirements-deep-cpu.txt
```

Для линтера и очистки ноутбуков можно дополнительно поставить инструменты из
`pyproject.toml`:

```bash
python -m pip install -e ".[dev]"
```

## Данные

В репозитории нет датасетов и обученных моделей. Скачать данные в единый каталог
`data/`:

```bash
python scripts/download_data.py
```

Titanic и House Prices скачиваются через Kaggle API (понадобится `kaggle.json`),
MNIST — через `torchvision`. Iris берётся из `scikit-learn`. Подробности — в
[data/README.md](data/README.md).

## Обучение

Классические модели:

```bash
# одна модель
python scripts/train.py --task iris --family classical --models knn

# набор моделей из конфига
python scripts/train.py --task iris --family classical --config configs/classical/iris.json
```

Глубокое обучение:

```bash
python scripts/train.py --task iris --family deep
# или с явным конфигом:
python scripts/train.py --family deep --config configs/deep/titanic.json
```

Каждый запуск создаёт отдельный каталог `artifacts/<task>/<family>/<model>/<run_id>/`
с конфигом, манифестом, сплитом, метриками, моделью и предсказаниями. Идентификатор
запуска уникален; запуски не перезаписывают друг друга.

Собрать сводный лидерборд:

```bash
python scripts/compare.py
```

Он запишет `reports/<task>/leaderboard.md`. Сравнивать числа стоит только внутри
одной пары `protocol`/`seed`.


## Результаты

Полный прогон всех моделей (классика + MLP, `seed=42`) в окружении из
`requirements.txt`:

- [Iris](reports/iris/leaderboard.md)
- [Titanic](reports/titanic/leaderboard.md)
- [House Prices](reports/house_prices/leaderboard.md)

В таблицах модели сгруппированы по `protocol`: `baseline` и `final` сравнивать
между собой нельзя. Внутри группы `final` у всех моделей, включая MLP, один и тот
же split и один и тот же preprocessing конкретной задачи. Детальные метрики и
артефакты отдельных запусков лежат локально в `artifacts/`.

## Проверки

```bash
python -m unittest discover -s tests -v
```

Глубокий smoke-тест автоматически пропускается, если PyTorch не установлен.

Тот же набор проверок запускается в GitHub Actions (`.github/workflows/tests.yml`):
установка пакета, `ruff` и `unittest`.

## Как расширять

- **Новая классическая модель** — одна запись `ModelSpec` в
  `src/mlcourse/classical/specs.py`: фабрика estimator-а, сетка, протокол.
- **Новая глубокая архитектура** — модель в `src/mlcourse/deep/models.py` и конфиг
  в `configs/deep/`.
- **Новая задача** — класс `Task` в `src/mlcourse/tasks/` и запись в реестре.
  Runner, спецификации и отчёты менять не нужно.

Ноутбуки — для исследования и демонстраций. Готовая логика переносится в пакет,
после чего скрипты и ноутбуки вызывают её, а не копируют. Полные правила:
[docs/notebook-policy.md](docs/notebook-policy.md).

## Старые результаты

Материалы до реорганизации лежат в `reports/legacy/` и в Git-истории (коммит
`d25be60`). Они получены по протоколу `legacy-v1` и не смешиваются с новыми
запусками.
