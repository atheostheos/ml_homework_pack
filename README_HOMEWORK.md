# Домашка ML / DL / DA

## Состав
- `ml_homework_notebook.ipynb` — задания
- `ml_utils.py` — загрузка данных и `save_joblib` / `load_joblib`
- `requirements.txt`
- `data/` — кэш датасетов (если папки нет, ноутбук скачает сам)

## Запуск
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook ml_homework_notebook.ipynb
```

Рабочая папка — корень архива (рядом с `ml_utils.py`).

Сдавать: заполненный ноутбук + файлы в `data/models/` (`hw_rul`, `hw_fail`, `hw_logs`, `hw_neu_cls_bundle`, `hw_neu_det_bundle`).
