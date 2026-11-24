#!/usr/bin/env bash
# Stop synthetic training if the externally cooled GPU becomes hot.
set -euo pipefail
mkdir -p logs
log=logs/gpu1_temperature.csv
session=${1:-pp_synth}
if [[ ! -f "$log" ]]; then echo 'timestamp_utc,temperature_c' > "$log"; fi
while tmux has-session -t "$session" 2>/dev/null; do
  temperature=$(nvidia-smi -i 1 --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d '[:space:]')
  printf '%s,%s\n' "$(date -u +%FT%TZ)" "$temperature" >> "$log"
  if (( temperature >= 75 )); then
    echo "GPU1 reached ${temperature} C; stopping $session" >> logs/gpu1_guard.log
    tmux kill-session -t "$session"
    exit 1
  fi
  sleep 30
done
