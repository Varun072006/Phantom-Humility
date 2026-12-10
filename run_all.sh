#!/usr/bin/env bash
# Runs every experiment in order, logging to results/run.log. Safe to restart: finished
# units are skipped. Usage: PY=/path/to/python bash run_all.sh [e1|loops|all]
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
mkdir -p results
log() { echo "[$(date '+%a %H:%M:%S')] $*" | tee -a results/run.log; }

what="${1:-all}"
[ -f results/gen0.pt ] || { log "gen0"; "$PY" -u gen0.py 2>&1 | tee -a results/run.log; }
if [ "$what" = e1 ] || [ "$what" = all ]; then
  log "E1"; "$PY" -u experiments.py e1 2>&1 | tee -a results/run.log
fi
if [ "$what" = loops ] || [ "$what" = all ]; then
  log "E2 rising K"; "$PY" -u experiments.py loop --seeds "${LOOP_SEEDS:-0,1}" --schedule 2,4,8,16,32 2>&1 | tee -a results/run.log
  log "E3 fixed K";  "$PY" -u experiments.py loop --seeds "${LOOP_SEEDS:-0,1}" --schedule 8,8,8,8,8   2>&1 | tee -a results/run.log
fi
log "analysis"; "$PY" -u analyze.py 2>&1 | tee -a results/run.log
log "done"
