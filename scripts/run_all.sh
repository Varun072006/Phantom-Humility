#!/usr/bin/env bash
# Runs every experiment in order, logging to results/run.log. Safe to restart: finished
# units are skipped. Usage: PY=/path/to/python bash scripts/run_all.sh [e1|loops|all]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
mkdir -p results
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a results/run.log; }

what="${1:-all}"
[ -f results/gen0.pt ] || { log "gen0"; "$PY" -u src/gen0.py 2>&1 | tee -a results/run.log; }
if [ "$what" = e1 ] || [ "$what" = all ]; then
  log "E1"; "$PY" -u src/experiments.py e1 2>&1 | tee -a results/run.log
fi
if [ "$what" = loops ] || [ "$what" = all ]; then
  for s in $(echo "${LOOP_SEEDS:-0,1,2}" | tr ',' ' '); do
    log "E2 rising K, seed $s"; "$PY" -u src/experiments.py loop --seeds "$s" --schedule 2,4,8,16,32 2>&1 | tee -a results/run.log
    log "E3 fixed K, seed $s";  "$PY" -u src/experiments.py loop --seeds "$s" --schedule 8,8,8,8,8   2>&1 | tee -a results/run.log
  done
fi
log "analysis"; "$PY" -u analysis/analyze.py 2>&1 | tee -a results/run.log
log "done"
