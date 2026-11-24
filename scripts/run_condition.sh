#!/usr/bin/env bash
set -euo pipefail

condition=${1:?real or synth}
gpu=${2:?GPU index}
case "$condition" in
  real) data=data/train_real.jsonl ;;
  synth)
    .venv/bin/python -c 'import json; assert json.load(open("results/leakage_audit.json"))["passed"], "synthetic audit failed"'
    data=data/train_synth.jsonl ;;
  *) echo "Unknown condition: $condition" >&2; exit 2 ;;
esac

mkdir -p logs checkpoints
for seed in 42 43 44; do
  output="checkpoints/${condition}_seed${seed}"
  log="logs/${condition}_seed${seed}.log"
  echo "Starting $condition seed $seed on GPU $gpu" | tee "$log"
  if CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/train.py --data "$data" --val data/val.jsonl --seed "$seed" --output "$output" >> "$log" 2>&1; then
    echo "success" > "$output/status.txt"
  else
    echo "failed" > "$output/status.txt"
    echo "Failed: $condition seed $seed; see $log" >&2
    exit 1
  fi
done
