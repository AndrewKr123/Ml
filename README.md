# Классическое и глубокое машинное обучение

Учебный проект классического и глубокого машинного обучения.
Titanic — бинарная классификация, Iris — многоклассовая классификация,
House Prices — регрессия. Для всех трёх задач сохранены классические модели,
включая KNN, SVM, деревья и ансамбли. Нейросети для трёх задач представлены в `notebooks/deep/`.

## Структура

```text
src/
├── datasets/          загрузка данных, признаки и разбиения
├── classical/         обучение sklearn-моделей и ансамблей
├── deep/              зарезервирован, только README
├── evaluation/        общие метрики классификации и регрессии
├── reporting/         сохранение результатов и метаданных запусков
└── paths.py           пути относительно корня проекта
scripts/
└── classical/         запуски классических моделей и проверка CV
configs/deep/          место для будущих конфигураций
notebooks/eda/         исследование трёх датасетов
notebooks/deep/        нейросети: обучение, ранняя остановка и визуализации
notebooks/experiments/ место для интерактивных сравнений
tutorials/classical/ теория существующих методов
tutorials/deep/      теоретические конспекты по глубокому обучению
artifacts/             отдельный каталог каждого запуска
reports/               сводные метрики, историческое руководство и миграция
tests/                проверки обучения, разбиений и совместимости
```

`data/<dataset>/{raw,processed}` и `questions/` сохраняют прежнее назначение.
Старые модули `src/*_preprocessing.py`, `src/experiments/` и команды
`scripts/train_*.py` — совместимые обёртки. Новый код следует писать в новых пакетах.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .

# Необязательно для классических моделей; PyTorch только для CPU:
python -m pip install -r requirements-deep-cpu.txt
```

Если окружение создано через `uv` и не содержит pip:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python -r requirements-deep-cpu.txt
```

PyTorch не импортируется при обычном запуске классических моделей.

## Классическое обучение

```bash
python scripts/classical/train_iris.py --knn-only
python scripts/classical/train_titanic.py --random-forest-only
python scripts/classical/train_house_prices.py --knn-only

# Все классические модели выбранной задачи (полный CV может быть долгим):
python scripts/classical/train_iris.py
```

У всех скриптов доступны `--test-size` (0.2) и `--random-state` (42).
Прежняя команда `python scripts/train_iris.py --knn-only` также работает.
Каждый запуск создаёт новый каталог `artifacts/<dataset>/<model>/<run_id>/`.
Для полного набора моделей имя каталога — `classical_suite`.
Состав файлов внутри сохранён: модели joblib, метрики, прогнозы и графики.
Полный запуск по-прежнему обновляет обработанные CSV в `data/`.

Сохранённые результаты разложены по алгоритмам в `models/<dataset>/<model>/legacy/`
и `models/<dataset>/<model>/<run_id>/`. Общие метрики и сравнения находятся в
`models/<dataset>/comparisons/legacy/`, а `networks/` зарезервирован для нейросетей.
Старые пути в `artifacts/` и плоские пути в `models/<dataset>/` сохранены как
ссылки для совместимости. Индивидуальные `metrics.json` исторических моделей
содержат извлечённые значения и ссылку на исходный общий отчёт; если ранее
веса модели не сохранялись, в её папке есть только метрики.
Новые запуски существующих скриптов по-прежнему записываются в `artifacts/`:
автоматический перенос в `models/` пока не реализован.
Проверка устойчивости `python scripts/classical/check_cv_stability.py`
по-прежнему работает с историческими моделями и сохраняет результаты рядом с ними.

## Глубокое обучение

Нейросети реализованы в ноутбуках [Iris](notebooks/deep/iris.ipynb),
[House Prices](notebooks/deep/house_price.ipynb) и [Titanic](notebooks/deep/titanic.ipynb).
В них сохранены графики обучения, начальные и лучшие параметры, предсказания и метрики.
Ранняя остановка отслеживает train и validation loss; лучшие веса выбираются по validation.
Новые результаты сохраняются в `artifacts/<dataset>/deep/runs/`.
В `tutorials/deep/` добавлен [конспект по backpropagation](tutorials/deep/backpropagation.ipynb)
с формулами и ручным примером, без исполняемого кода.

## Общий формат запуска

Классические эксперименты сохраняют:

- `config.json` — параметры эксперимента;
- `split.json` — исходные индексы строк в разбиениях;
- `run.json` — версии библиотек, идентификатор запуска, статус;
- `run_metrics.json` — единая структура `models → имя → train/validation/test/cv`
  и время обучения с оценкой/сохранением результатов.

Идентификатор содержит время UTC и случайный суффикс. Запуски не перезаписываются.
Для старых классических функций, не вычисляющих train-метрики, поле `train`
равно `null`; отсутствующие validation/CV тоже обозначаются `null`.
Оригинальные форматы `metrics.json` сохранены для совместимости.

## Результаты моделей

В таблицах приведены test-метрики сохранённых итоговых конфигураций каждой модели.
Для классических моделей использованы JSON из `models/<dataset>/<model>/legacy/`:
это результаты сохранённого подбора параметров, где он выполнялся, а не максимум
каждой метрики по отдельности. Повторные KNN-запуски содержат те же значения.
Для нейросетей среди JSON в `models` и `artifacts` выбран запуск с минимальным
validation loss; все метрики строки относятся к одной модели и одной эпохе.
При одинаковом validation loss предпочтение отдано более позднему запуску.
Test не используется для выбора запуска или эпохи.

Test — отложенные 20% размеченных данных (`random_state=42`), а не Kaggle `test.csv`.
В классификации разбиение стратифицировано. Нейросети дополнительно выделяют
validation из обучающей части: примерно 64% / 16% / 20% на train / validation / test.
Классические модели используют 80% для обучения и внутренней CV; предобработка
также отличается. Таблицы описывают сохранённые эксперименты с этими протоколами.
Ссылка в названии модели ведёт к исходному JSON. «—» означает, что метрика не сохранена.

### Iris

Precision, Recall и F1 усреднены по классам (macro); ROC-AUC — One-vs-Rest.

| Модель | Accuracy | Precision macro | Recall macro | F1 macro | ROC-AUC OVR |
|---|---:|---:|---:|---:|---:|
| [Baseline Logistic Regression](models/iris/baseline/legacy/metrics.json) | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9883 |
| [Logistic Regression](models/iris/logistic_regression/legacy/metrics.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | 1.0000 |
| [SVM Linear](models/iris/svm_linear/legacy/metrics.json) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| [SVM RBF](models/iris/svm_rbf/legacy/metrics.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | 1.0000 |
| [Decision Tree](models/iris/decision_tree/legacy/metrics.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | 0.9717 |
| [XGBoost](models/iris/xgboost/legacy/metrics.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | 0.9800 |
| [Random Forest](models/iris/random_forest/legacy/random_forest_metrics.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | 0.9867 |
| [KNN](models/iris/knn/legacy/knn_metrics.json) | 0.9000 | 0.9024 | 0.9000 | 0.8997 | 0.9850 |
| [Нейросеть (MLP)](artifacts/iris/deep/runs/20261216_190036_962478.json) | 0.9667 | 0.9697 | 0.9667 | 0.9666 | — |

### House Prices

MAE и RMSE указаны в долларах, MAPE — в процентах. Для ошибок меньшее значение лучше, для R² — большее.

| Модель | MAE, $ | RMSE, $ | MAPE, % | RMSLE | R² |
|---|---:|---:|---:|---:|---:|
| [Baseline Linear Regression](models/house_prices/baseline/legacy/metrics.json) | 22978.93 | 36839.73 | 13.46 | — | 0.8231 |
| [Ridge](models/house_prices/ridge/legacy/metrics.json) | 16414.40 | 28243.03 | 9.39 | — | 0.8960 |
| [Decision Tree](models/house_prices/decision_tree/legacy/metrics.json) | 22894.41 | 36688.19 | 13.27 | — | 0.8245 |
| [LightGBM](models/house_prices/lightgbm/legacy/metrics.json) | 16236.66 | 28848.83 | 9.66 | — | 0.8915 |
| [Random Forest](models/house_prices/random_forest/legacy/random_forest_metrics.json) | 16219.52 | 28409.00 | 9.66 | — | 0.8948 |
| [KNN](models/house_prices/knn/legacy/knn_metrics.json) | 21307.59 | 37732.32 | 12.39 | — | 0.8144 |
| [Нейросеть (MLP)](artifacts/house_prices/deep/runs/20261216_185413_151279.json) | 17258.91 | 32607.67 | — | 0.1408 | 0.8614 |

### Titanic

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| [Baseline Logistic Regression](models/titanic/baseline/legacy/metrics.json) | 0.8045 | 0.7656 | 0.7101 | 0.7368 | 0.8515 |
| [Logistic Regression](models/titanic/logistic_regression/legacy/metrics.json) | 0.8268 | 0.7969 | 0.7391 | 0.7669 | 0.8648 |
| [SVM Linear](models/titanic/svm_linear/legacy/metrics.json) | 0.7821 | 0.7500 | 0.6522 | 0.6977 | 0.8465 |
| [SVM RBF](models/titanic/svm_rbf/legacy/metrics.json) | 0.8380 | 0.8571 | 0.6957 | 0.7680 | 0.8557 |
| [Decision Tree](models/titanic/decision_tree/legacy/metrics.json) | 0.8212 | 0.7681 | 0.7681 | 0.7681 | 0.8509 |
| [CatBoost](models/titanic/catboost/legacy/metrics.json) | 0.8324 | 0.8095 | 0.7391 | 0.7727 | 0.8485 |
| [Random Forest](models/titanic/random_forest/legacy/random_forest_metrics.json) | 0.8156 | 0.8333 | 0.6522 | 0.7317 | 0.8517 |
| [KNN](models/titanic/knn/legacy/knn_metrics.json) | 0.8324 | 0.8421 | 0.6957 | 0.7619 | 0.8574 |
| [MLP — минимум validation loss](models/titanic/deep/runs/20261210_170105_303100.json) | 0.8156 | 0.8103 | 0.6812 | 0.7402 | 0.8540 |
| [MLP — новый запуск, эпоха 22](artifacts/titanic/deep/runs/20261216_193306_527196.json) | 0.8324 | 0.8421 | 0.6957 | 0.7619 | 0.8613 |

В новом запуске Titanic (`24 → 32 → 16 → 1`) лучшая эпоха — 22,
обучение остановлено на 62-й эпохе. По сравнению с предыдущим запуском
ноутбука test accuracy увеличилась с 0.8045 до 0.8324, ROC-AUC — с 0.8136
до 0.8613, validation loss снизился с 0.508906 до 0.433486.
Глобальный минимум по validation loss остаётся 0.431619; новый запуск
показан отдельно, без замены критерия выбора на test-метрики.
Результаты House Prices не изменились: лучшая эпоха — 89.

### Loss и выбранные эпохи нейросетей

| Задача | Лучшая эпоха | Train loss | Validation loss | Test loss |
|---|---:|---:|---:|---:|
| Iris | 1000 | 0.039436 | 0.094168 | 0.092755 |
| House Prices | 89 | 0.056215 | 0.110100 | 0.132719 |
| Titanic — минимум validation loss | 134 | 0.372300 | 0.431619 | 0.438228 |
| Titanic — новый запуск | 22 | 0.378096 | 0.433486 | 0.438924 |

Loss: Iris — CrossEntropyLoss; Titanic — BCEWithLogitsLoss; House Prices — MSE



## Протокол оценки

Сводные исторические результаты находятся в
[reports/MODEL_METRICS_TRAIN_TEST.md](reports/MODEL_METRICS_TRAIN_TEST.md).
Корневой файл с прежним именем ссылается на этот отчёт.

Перенос каталогов не меняет историческую методику классических экспериментов:
часть импутации Titanic/House Prices и выбор логарифмируемых признаков
по-прежнему выполняются до внутренней CV. Это отмечено как `legacy-v1`
в конфигурациях новых классических запусков. Внешний hold-out независим.
Исправление внутренней изоляции предобработки потребует отдельного пересчёта
результатов; исторические числа нельзя смешивать с новым протоколом.

## Учебные материалы и проверки

```bash
jupyter lab notebooks/eda/03_iris_eda.ipynb
jupyter lab tutorials/classical/knn.ipynb
python -m unittest discover -s tests -v
```

Подробности прежних моделей и результаты сохранены в
[историческом руководстве](reports/CLASSICAL_GUIDE.md).
Карта переноса находится в [reports/PROJECT_MIGRATION.md](reports/PROJECT_MIGRATION.md).
