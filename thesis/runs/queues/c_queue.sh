#!/usr/bin/env bash
# Experiment C: the three levels with Horn's stop-circle features recounted at 200 m.
# Waits for experiment B (b_queue.sh) to finish and for the recount to pass its checks
# (data/circle200/READY, written only by the check script when every check passes),
# then runs one trial and the three runs one after another.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat --seed 42"

echo "$(date '+%F %T') waiting for experiment B to finish"
while pgrep -f "bash b_queue.sh" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') B done; waiting for data/circle200/READY"
for i in $(seq 1 1440); do [ -f data/circle200/READY ] && break; sleep 60; done
[ -f data/circle200/READY ] || { echo "QUEUE STOPPED: no READY after 24 h"; exit 1; }
sleep 60

echo "$(date '+%F %T') trial start"
mkdir -p data/memcheck/circle200
$PY bus-embeddings/thesis/trial_run.py data/memcheck/circle200/summary.txt --artifacts-dir data/circle200/artifacts \
  > data/memcheck/circle200/runner.out 2>&1 < /dev/null
if ! grep -q "Exit code: 0\." data/memcheck/circle200/summary.txt; then
  echo "QUEUE STOPPED: trial failed (data/memcheck/circle200/summary.txt)"; exit 1; fi
echo "$(date '+%F %T') trial passed"
sleep 60

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  sleep 60
}

run L0_200m/run1_seed42 --artifacts-dir data/circle200/artifacts
run L1_200m/run1_seed42 --artifacts-dir data/circle200/l1 --set use-corridor-l1=true
run L2_top100_jev_200m/run1_seed42 --artifacts-dir data/circle200/l2_top100_jev --set use-corridor-l2=true
echo "$(date '+%F %T') QUEUE DONE"
