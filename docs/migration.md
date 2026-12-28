# Что изменилось при реорганизации

Ветка `refactor/ml-structure-cleanup` начинается с коммита `d25be60`.

## Код

| Было | Стало |
|---|---|
| `src/datasets/` | `src/mlcourse/tasks/` (загрузка, сплиты, preprocessing) |
| `src/evaluation/` | `src/mlcourse/evaluation/` |
| `src/classical/` с 22 функциями `train_*` | `src/mlcourse/classical/specs.py` + один `runner.py` |
| `src/reporting/` с функциями под каждую модель | общий `experiments/store.py` |
| `src/experiments/` (алиасы) | удалён; история в Git |
| `src/*_preprocessing.py` (алиасы) | удалены |
| `scripts/train_<dataset>.py` (обёртки) | `scripts/train.py` + `mlcourse.cli` |
| `scripts/classical/train_*.py` | удалены; запуск через `scripts/train.py` |
| `utils/plotting.py` | `src/mlcourse/evaluation/plots.py` |
| `src/deep/README.md` (заготовка) | `src/mlcourse/deep/` с моделями и trainer-ом |

Глубокое обучение больше не живёт только в ноутбуках: модели, цикл обучения,
early stopping, сохранение checkpoint-а и метаданных вынесены в `src/mlcourse/deep`.

Все старые импорты и совместимые обёртки удалены. Если нужен старый код, он
доступен в Git-истории. Не надо поддерживать два поколения путей внутри
учебного репозитория.

## Данные

- MNIST перенесён из корня и `tutorials/deep/.MNIST` в единый каталог
  `data/mnist/MNIST/raw/`.
- `data/` больше не коммитится (кроме `data/README.md`). Скачать данные:
  `python scripts/download_data.py`.
- Обработанные CSV `data/*/processed/` удалены: preprocessing теперь выполняется
  внутри пайплайна и не хранится в Git.
- `scripts/download_data.py` использует единый `DATA` из `mlcourse.paths`.

## Результаты

- `models/` и старые `artifacts/` удалены из рабочего дерева и не коммитятся.
- Новые запуски создают `artifacts/<task>/<family>/<model>/<run_id>/` с манифестом.
- Старые результаты остались в Git-истории (`d25be60`) и в
  `reports/legacy/`.
- `reports/<task>/leaderboard.md` генерируется `scripts/compare.py`.

## Ноутбуки и проверки

- EDA-ноутбуки сокращены до разведки данных: обучение моделей вынесено в
  воспроизводимые скрипты.
- `notebooks/deep/` превращены в тонкие демонстрации `run_deep`; старые
  подробные версии доступны в Git-истории.
- Старый `scripts/check_cv_stability.py` удалён вместе с legacy-слоем
  `models/`. Его исторические результаты сохранены в `reports/legacy/`;
  повторную CV можно будет вернуть поверх нового `Task`/preprocessing.
- Добавлены тесты новых задач, runner-а, хранилища и deep smoke-тест,
  а также GitHub Actions workflow для lint и тестов.

## Документация

- `reports/PROJECT_MIGRATION.md` заменён этим файлом.
- `reports/CLASSICAL_GUIDE.md` и
  `reports/MODEL_METRICS_TRAIN_TEST.md` перенесены в `reports/legacy/` как
  исторические документы.
- README сокращён: быстрый старт, структура, ссылки. Ручные таблицы результатов
  убраны в пользу генерируемого лидерборда.

## Что делать после обновления ветки

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
# для deep:
python -m pip install -r requirements-deep-cpu.txt

python scripts/download_data.py   # если data/ ещё не скачан
python scripts/train.py --task iris --family classical --models knn
python scripts/compare.py
python -m unittest discover -s tests -v
```
