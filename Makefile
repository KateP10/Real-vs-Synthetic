PYTHON ?= python3
MODEL ?= Qwen/Qwen2.5-1.5B-Instruct
TEACHER ?= Qwen/Qwen2.5-7B-Instruct-AWQ
SEED ?= 42

.PHONY: audit generate filter train-real train-synth predict-base smoke
audit:
	$(PYTHON) scripts/check_protocol.py --train-pool data/train_pool.jsonl --val data/val.jsonl --test data/test.jsonl --seeds seeds.jsonl --synth data/train_synth.jsonl --output results/leakage_audit.json

generate:
	$(PYTHON) scripts/generate.py --seeds seeds.jsonl --output data/raw.jsonl --model $(TEACHER) --count 3500

filter:
	$(PYTHON) scripts/filter.py --raw data/raw.jsonl --train-pool data/train_pool.jsonl --val data/val.jsonl --test data/test.jsonl --output data/train_synth.jsonl --target 2000

train-real:
	$(PYTHON) scripts/train.py --data data/train_real.jsonl --val data/val.jsonl --model $(MODEL) --seed $(SEED) --output checkpoints/real_seed$(SEED)

train-synth: audit
	$(PYTHON) scripts/train.py --data data/train_synth.jsonl --val data/val.jsonl --model $(MODEL) --seed $(SEED) --output checkpoints/synth_seed$(SEED)

predict-base:
	$(PYTHON) scripts/predict.py --test data/test.jsonl --model $(MODEL) --output preds/base_test.jsonl

# Requires vLLM listening on localhost:8000 and one CUDA GPU.
smoke:
	$(PYTHON) scripts/generate.py --seeds seeds.jsonl --output /tmp/pp-smoke-raw.jsonl --model $(TEACHER) --count 100 --limit 100
	$(PYTHON) scripts/filter.py --raw /tmp/pp-smoke-raw.jsonl --train-pool data/train_pool.jsonl --val data/val.jsonl --test data/test.jsonl --output /tmp/pp-smoke-synth.jsonl --target 50 --limit 100
	$(PYTHON) scripts/train.py --data /tmp/pp-smoke-synth.jsonl --val data/val.jsonl --model $(MODEL) --seed 42 --output /tmp/pp-smoke-model --limit 50 --epochs 1
	$(PYTHON) scripts/predict.py --test data/test.jsonl --model $(MODEL) --adapter /tmp/pp-smoke-model/best_adapter --output /tmp/pp-smoke-preds.jsonl --limit 50
	$(PYTHON) scripts/eval.py --test data/test.jsonl --preds /tmp/pp-smoke-preds.jsonl --output /tmp/pp-smoke-metrics.csv --limit 50
