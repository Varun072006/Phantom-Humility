#!/usr/bin/env bash
# Replaces run_all.sh's loop phase with a seed-major order, so E2 and E3 for seed 0 finish
# first and the main comparison (H3) exists as early as possible. Waits for E1 to finish.
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a results/run.log; }

# 1. wait until E1 is complete and run_all.sh has started its own E2, then stop that
until [ "$(grep -c '"rule"' results/e1.json 2>/dev/null || echo 0)" -ge 21 ] && grep -q "E2 rising K" results/run.log; do sleep 15; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'experiments.py loop' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" ; sleep 8
log "seed-major loops (E1 complete, run_all loop phase stopped)"

for s in $(echo "${LOOP_SEEDS:-0,1,2}" | tr ',' ' '); do
  log "E2 rising K, seed $s"; "$PY" -u experiments.py loop --seeds "$s" --schedule 2,4,8,16,32 2>&1 | tee -a results/run.log
  log "E3 fixed K, seed $s";  "$PY" -u experiments.py loop --seeds "$s" --schedule 8,8,8,8,8   2>&1 | tee -a results/run.log
done
log "analysis"; "$PY" -u analyze.py 2>&1 | tee -a results/run.log
log "done"
