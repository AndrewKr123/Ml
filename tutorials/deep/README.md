# Глубокое обучение

Учебные материалы. Реализации проекта живут в `src/mlcourse/deep/`, а не здесь.

- [Обратное распространение ошибки](backpropagation.ipynb) — цепное правило,
  вычислительный граф, ручной пример и проверка производных. По мотивам
  [слайдов Филиппа Ульянкина](https://github.com/FUlyankin/deep_learning_pytorch/blob/main/week04_backprop/nn_slides_4.pdf).
- [Первая сеть](firstnetwork.ipynb) — MNIST, DataLoader, простая полносвязная сеть.
- [Основы PyTorch](pytorch_base.ipynb) — тензоры, устройства, autograd.
- [Матричное дифференцирование](matrix_diff.md) — конспект формул.

Черновики `SNN.py` и `pytorch_study.py` оставлены как материалы для самостоятельной
доработки; они не подключены к основному пайплайну.

Данные MNIST скачиваются в `data/mnist/`:

```bash
python scripts/download_data.py
```

Для запуска deep-примеров нужны PyTorch и torchvision (см.
`requirements-deep-cpu.txt`).
