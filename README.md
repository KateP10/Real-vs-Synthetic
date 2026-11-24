# Real-vs-Synthetic

Данные и протокол эксперимента: [README_DATA.md](README_DATA.md).

## Скрипты эксперимента

Рабочая копия включает `scripts/generate.py`, `filter.py`, `train.py`, `predict.py`, `eval.py` и `Makefile`. Запускайте команды из корня репозитория. Для обучения нужен сервер с CUDA; `requirements-ml.txt` фиксирует версии обучения и оценки. vLLM для генерации устанавливайте в отдельное окружение, чтобы его зависимости не меняли окружение обучения.

Присланный `data/train_synth.jsonl` — версия `train_synth_filtered2000_v1.jsonl`. До её использования выполните `make audit` и проверьте `results/leakage_audit.json`. Файлы `data/raw.jsonl` и история его фильтрации не были присланы: генератор и фильтр позволяют воспроизвести новый набор, но не восстановить происхождение присланного набора задним числом.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-ml.txt
make PYTHON=.venv/bin/python audit
```

Пробный сквозной прогон требует запущенного vLLM на `localhost:8000` и GPU: `make PYTHON=.venv/bin/python smoke`. Результаты сохраняются в `/tmp/pp-smoke-*`, а чекпоинты основных прогонов — в `checkpoints/` (каталог исключён из git). Если присланный набор уже прошёл аудит, ночная генерация для обучения B не требуется.

Учителя запускайте на отдельной GPU в отдельном окружении vLLM: `CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --host 127.0.0.1 --port 8000 --max-model-len 2048`. Перед большим прогоном проверьте загрузку модели на доступной VRAM. Для нового набора: `make PYTHON=.venv/bin/python generate`, затем `make PYTHON=.venv/bin/python filter` и `make PYTHON=.venv/bin/python audit`. Генератор продолжает работу по ID уже записанных строк, поэтому после сбоя достаточно повторить команду.

Для каждого из seed 42, 43, 44 запускайте в отдельном `tmux` сеансе, подставляя значение `SEED`:

На двух GPU шесть запусков можно выполнять очередями: `bash scripts/run_condition.sh real 0` и `bash scripts/run_condition.sh synth 1` в отдельных сеансах `tmux`. Скрипт проверяет успешность аудита перед synthetic, пишет `logs/*.log` и `checkpoints/*/status.txt`.

```bash
CUDA_VISIBLE_DEVICES=0 make PYTHON=.venv/bin/python train-real SEED=42
CUDA_VISIBLE_DEVICES=0 make PYTHON=.venv/bin/python train-synth SEED=42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/predict.py --adapter checkpoints/real_seed42/best_adapter --output preds/real_seed42_test.jsonl
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/predict.py --adapter checkpoints/synth_seed42/best_adapter --output preds/synth_seed42_test.jsonl
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval.py --preds preds/real_seed42_test.jsonl --output results/real_seed42.csv
```

Базовая модель: `make PYTHON=.venv/bin/python predict-base`. Скрипт `train.py` по умолчанию использует microbatch 1 и accumulation 16 (эффективный batch 16 на одной карте); `--batch-size` и `--grad-accum` позволяют проверить другой режим. В обоих условиях используйте одинаковые значения и одинаковый шаблон промпта из `scripts/common.py`.
