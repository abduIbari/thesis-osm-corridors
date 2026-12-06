#!/usr/bin/env bash
# Remaining level 2 runs (2026-11-24): seeds 142 and 242 for L2_top500_jev, then seed 42 for the two
# versions without the OpenJev filter (top100_all, top500_all). Then per-city scores for all four.
# The _all versions have the same 64 columns and code path as the _jev ones (both passed trials), so no trial.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"
L2="--set use-corridor-l2=true"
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

run L2_top500_jev/run2_seed142 --artifacts-dir data/corridor/l2_top500_jev $L2 --seed 142
run L2_top500_jev/run3_seed242 --artifacts-dir data/corridor/l2_top500_jev $L2 --seed 242
run L2_top100_all/run1_seed42 --artifacts-dir data/corridor/l2_top100_all $L2 --seed 42
run L2_top500_all/run1_seed42 --artifacts-dir data/corridor/l2_top500_all $L2 --seed 42

for R in $DONE; do
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
done
echo "$(date '+%F %T') QUEUE DONE"
