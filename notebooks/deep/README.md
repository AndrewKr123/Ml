# Нейросети

Тонкие демонстрации запуска MLP через общий deep-пакет.

- [House Prices](house_price.ipynb) — регрессия цены дома.
- [Titanic](titanic.ipynb) — бинарная классификация.
- [Iris](iris.ipynb) — классификация трёх видов ирисов.

Ноутбуки не содержат собственного цикла обучения. Они:

1. читают конфиг из `configs/deep/<task>.json`;
2. вызывают `mlcourse.deep.runner.run_deep`;
3. читают метрики, историю и предсказания из созданного запуска.

Зависимости: `requirements.txt` и `requirements-deep-cpu.txt`
(PyTorch + torchvision для CPU). Готовая логика обучения находится в
`src/mlcourse/deep/`.
