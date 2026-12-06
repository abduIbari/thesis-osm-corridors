#!/usr/bin/env bash
# City balance "sqrt" for the levels (2026-11-30, user's choice after L0 sqrt ≈ off on val-spatial):
# L1 and L2_top100_jev with --set train-city-balance=sqrt, seed 42, from main 9d6e7b6.
# Then per-city scores for both.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat --set train-city-balance=sqrt"
DONE=""

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  DONE="$DONE $R"
  sleep 60   # let RAM and swap settle before the next run
}

run L1_sqrt/run1_seed42 --artifacts-dir data/corridor/l1 --set use-corridor-l1=true --seed 42
run L2_top100_jev_sqrt/run1_seed42 --artifacts-dir data/corridor/l2_top100_jev --set use-corridor-l2=true --seed 42

for R in $DONE; do
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
done
echo "$(date '+%F %T') QUEUE DONE"
