# Сравнение экспериментов

Здесь можно размещать исследовательские ноутбуки, которые читают результаты из
`artifacts/`. Обучение и подбор гиперпараметров выполняются воспроизводимыми
запусками:

```bash
python scripts/train.py --task iris --family classical --models all
python scripts/train.py --task iris --family deep
python scripts/compare.py
```

Ноутбук не должен содержать единственную копию кода обучения. Сравнивайте
результаты только внутри одной пары `protocol`/`seed` и проверяйте, что
используется один и тот же split (`split.json`).
