# Данные

Каталог данных не хранится в Git. Здесь должны появиться:

- `titanic/raw/` — файлы Kaggle Titanic;
- `house_prices/raw/` — файлы Kaggle House Prices;
- `mnist/` — MNIST в формате torchvision (`mnist/MNIST/raw/`).

Скачать всё одной командой (нужны интернет и Kaggle API для Titanic/House Prices):

```bash
python scripts/download_data.py
```

Iris загружается из `scikit-learn`, отдельные файлы не нужны. Если в
`data/iris/raw/` положить CSV с колонками Iris, задача тоже сможет его прочитать.

Каталог можно переопределить переменной окружения `ML_DATA_DIR`.
