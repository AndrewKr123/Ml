# Артефакты запусков

Артефакты не коммитятся и лежат только локально. Один запуск — один каталог:

```text
artifacts/<task>/<family>/<model>/<run_id>/
├── config.json       # параметры эксперимента
├── manifest.json     # schema, git commit, версии, команда, статус, хеши данных
├── split.json        # индексы train/validation/test
├── metrics.json      # единая схема метрик
├── model.joblib      # для классических моделей
├── model.pt          # для нейросетей
├── preprocessor.joblib
├── predictions.csv
├── history.csv       # для нейросетей
└── submission.csv    # если у задачи есть Kaggle test
```

Сгенерировать сводный лидерборд:

```bash
python scripts/compare.py
```

Он запишет `reports/<task>/leaderboard.md`. Сравнивать числа стоит только внутри
пары `protocol`/`seed`: у разных протоколов preprocessing разный.

Старые результаты до реорганизации сохранены в Git-истории (коммит `d25be60`) и
в `reports/legacy/MODEL_METRICS_TRAIN_TEST.md`.
