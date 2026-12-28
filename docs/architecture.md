# Архитектура проекта

Проект разделяет три вещи:

1. **задачу** — данные, разбиение, подготовка признаков и метрики;
2. **семейство моделей** — классические алгоритмы или глубокое обучение;
3. **эксперимент** — конфиг, запуск, сохранённые артефакты и отчёты.

Классические модели и MLP используют один и тот же объект задачи. Поэтому внешний
test, подготовка признаков и метрики для них совпадают, а не задаются копипастой в
каждом скрипте.

## Карта пакета

```text
src/mlcourse/
├── paths.py              пути ROOT / DATA / ARTIFACTS / REPORTS / CONFIGS
├── tasks/                контракт задачи и три реализации
│   ├── base.py
│   ├── splits.py
│   ├── iris.py
│   ├── titanic.py
│   └── house_prices.py
├── evaluation/           метрики и графики
│   ├── metrics.py
│   └── plots.py
├── classical/            спецификации моделей и общий runner
│   ├── specs.py
│   └── runner.py
├── deep/                 MLP, trainer и запуск deep-экспериментов
│   ├── models.py
│   ├── trainer.py
│   └── runner.py
├── experiments/          единое хранилище и лидерборд
│   ├── store.py
│   └── report.py
└── cli.py                команды train / compare
```

Скрипты в `scripts/` — тонкие обёртки. Логика обучения в них не живёт.

## Задача

`Task` в `tasks/base.py` отвечает за:

- загрузку размеченных данных (`load_labeled`);
- train/test и train/validation/test разбиения;
- `feature_frame` — что считать признаками;
- `build_preprocessor(protocol, seed)` — sklearn-трансформер;
- преобразование таргета (`log1p` для House Prices);
- вычисление метрик и scoring;
- Kaggle submission, если он нужен.

Все обучаемые преобразования находятся внутри sklearn-пайплайна и обучаются
только на train (а внутри CV — только на train-части каждого фолда). Статистики
не считаются по validation или test.

Текущая задача описана в `tasks/<task>.py`. Новая задача — это новый класс
`Task` и запись в реестре `tasks/__init__.py`.

## Классические модели

Модель — это запись `ModelSpec`:

```python
ModelSpec(
    name="knn",
    estimator=lambda seed: KNeighborsClassifier(n_jobs=1),
    grid={"model__n_neighbors": [3, 5, 7, 11, 15, 21]},
    protocol="final",
)
```

`classical/runner.py` один раз для всех моделей:

1. загружает задачу и делает split;
2. собирает `Pipeline([("preprocess", ...), ("model", estimator)])`;
3. запускает `GridSearchCV` (если есть сетка);
4. считает train/test метрики;
5. сохраняет модель, предсказания, split и метаданные;
6. при наличии Kaggle test делает `submission.csv`.

Добавить классическую модель — добавить одну запись в `classical/specs.py`.
Добавить датасет — только реализовать `Task`; runner и спецификации моделей
менять не нужно.

## Глубокое обучение

- `deep/models.py` — фабрика MLP;
- `deep/trainer.py` — один цикл обучения с early stopping и восстановлением
  лучшего `state_dict` по validation loss;
- `deep/runner.py` — подготовка данных через тот же task/preprocessor, обучение,
  метрики и сохранение checkpoint-а.

Конфиги лежат в `configs/deep/<task>.json`. Архитектура, dropout, optimizer и
параметры early stopping задаются данными, а не копируются в ноутбук.

## Хранилище запусков

Артефакты не коммитятся. Структура:

```text
artifacts/<task>/<family>/<model>/<run_id>/
├── config.json
├── manifest.json
├── split.json
├── metrics.json
├── model.joblib | model.pt
├── predictions.csv
├── history.csv            # deep
├── preprocessor.joblib    # deep
├── target_scaler.joblib   # deep, если использовался
└── submission.csv         # если есть Kaggle test
```

`manifest.json` хранит `schema_version`, git-коммит, версии библиотек, команду,
факт «грязного» рабочего дерева и SHA-256 исходных файлов. `metrics.json` для
обеих семей использует верхнеуровневые секции `train`, `validation`, `test`, `cv`;
у deep дополнительно есть `training`.

Идентификатор запуска содержит UTC-время и случайный суффикс, поэтому запуски не
перезаписывают друг друга.

## Отчёты

`scripts/compare.py` читает завершённые запуски из `artifacts/` и пишет
`reports/<task>/leaderboard.md`. README не содержит вручную обновляемых таблиц.
Сравнивать стоит строки внутри одной пары `protocol`/`seed`: разные протоколы
могут иметь разный preprocessing.

Старые результаты до рефакторинга лежат в `reports/legacy/` и в Git-истории.
