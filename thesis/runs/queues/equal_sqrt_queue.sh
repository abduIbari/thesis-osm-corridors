#!/usr/bin/env bash
# Replaces the rest of equal_queue.sh (2026-11-30, user's choice after L0 equal scored worse on val-spatial):
# wait for the running L1_equal seed 42, then L2_top100_jev equal seed 42, then L0 sqrt seed 42.
# Seeds 142 and 242 of equal are dropped for now. Then per-city scores for all four seed-42 runs.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"

L1R=data/runs/L1_equal/run1_seed42
P=$(cat $L1R/runner.pid)
echo "$(date '+%F %T') waiting for $L1R (pid $P)"
while [ -e /proc/$P ]; do sleep 60; done
echo "$(date '+%F %T') end $L1R"
if grep -q "attempts failed" "$L1R/summary.md"; then echo "QUEUE STOPPED: $L1R failed"; exit 1; fi
sleep 60
DONE="data/runs/L0_equal/run1_seed42 $L1R"

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  DONE="$DONE $R"
  sleep 60   # let RAM and swap settle before the next run
}

run L2_top100_jev_equal/run1_seed42 --set train-city-balance=equal --artifacts-dir data/corridor/l2_top100_jev --set use-corridor-l2=true --seed 42
run L0_sqrt/run1_seed42 --set train-city-balance=sqrt --artifacts-dir data/artifacts --seed 42

for R in $DONE; do
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
done
echo "$(date '+%F %T') QUEUE DONE"
