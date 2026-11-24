# Команды серверных прогонов для RUNBOOK

Рабочий каталог сервера: `/home/aiserver/ProjectPractice`. Окружение: `.venv/bin/python` (Python 3.11, зависимости из `requirements-ml.txt`). GPU0 — ASUS, GPU1 — Gigabyte на момент запуска эксперимента; после изменения слотов сверять индексы через `nvidia-smi`.

```bash
cd /home/aiserver/ProjectPractice
.venv/bin/python scripts/check_protocol.py --train-pool data/train_pool.jsonl --val data/val.jsonl --test data/test.jsonl --seeds seeds.jsonl --synth data/train_synth.jsonl --output results/leakage_audit.json
bash scripts/run_condition.sh real 0
bash scripts/run_condition.sh synth 1
bash scripts/run_predictions.sh real 0
bash scripts/run_predictions.sh synth 1
```

Запуски `run_condition.sh` и `run_predictions.sh` выполняются в отдельных сеансах `tmux`; их можно запустить одновременно на разных GPU. Скрипты последовательно обрабатывают seed 42, 43, 44. Инференс на каждой карте начинается после завершения её обучающих прогонов. Чекпоинты остаются в `checkpoints/` на сервере, для команды копируются `logs/*.csv`, `preds/*_test.jsonl` и `results/*.csv`. Дополнительная проверка без дообучения создаёт `preds/base_test.jsonl`.

Итоговый аудит синтетики прошёл: 2000 записей, ошибок происхождения seed нет, максимальная ROUGE-L F1 с val/test $0.5926 < 0.6$. Все шесть обучений и семь прогонов инференса завершились успешно. Для повторного прогона использовать сохранённые версии кода и данных; текущие файлы предсказаний содержат ровно по 2000 строк.
