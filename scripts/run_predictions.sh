#!/usr/bin/env bash
set -euo pipefail

condition=${1:?real or synth}
gpu=${2:?GPU index}
case "$condition" in real|synth) ;; *) exit 2 ;; esac
mkdir -p preds results logs

run_one() {
  local name=$1 adapter=${2:-}
  local output="preds/${name}_test.jsonl"
  local -a options=()
  if [[ -n "$adapter" ]]; then options+=(--adapter "$adapter"); fi
  echo "Starting predictions $name on GPU $gpu" > "logs/predict_${name}.log"
  CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python scripts/predict.py --test data/test.jsonl --output "$output" "${options[@]}" >> "logs/predict_${name}.log" 2>&1
  .venv/bin/python scripts/eval.py --test data/test.jsonl --preds "$output" --output "results/${name}_per_example.csv" >> "logs/predict_${name}.log" 2>&1
  echo success > "preds/${name}.status"
}

if [[ "$condition" == real ]]; then run_one base; fi
for seed in 42 43 44; do
  test "$(cat "checkpoints/${condition}_seed${seed}/status.txt")" = success
  run_one "${condition}_seed${seed}" "checkpoints/${condition}_seed${seed}/best_adapter"
done
