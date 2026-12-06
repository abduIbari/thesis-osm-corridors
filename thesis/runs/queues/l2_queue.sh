#!/usr/bin/env bash
# Level 2 follow-up (2026-11-22): seeds 142 and 242 for L2_top100_jev, then L2_top500_jev seed 42.
# The top-500 version has never run, so it gets a 1-epoch trial first; its full run starts only if the trial passed.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"
L2="--set use-corridor-l2=true"

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  sleep 60   # let RAM and swap settle before the next run
}

echo "$(date '+%F %T') start trial l2_top500_jev"
mkdir -p data/memcheck/l2_top500_trial
$PY bus-embeddings/thesis/trial_run.py data/memcheck/l2_top500_trial/summary.txt \
  --artifacts-dir data/corridor/l2_top500_jev $L2
if grep -q "Exit code: 0\." data/memcheck/l2_top500_trial/summary.txt; then TRIAL_OK=1; else TRIAL_OK=0; fi
echo "$(date '+%F %T') end trial, passed: $TRIAL_OK"
sleep 60

run L2_top100_jev/run2_seed142 --artifacts-dir data/corridor/l2_top100_jev $L2 --seed 142
run L2_top100_jev/run3_seed242 --artifacts-dir data/corridor/l2_top100_jev $L2 --seed 242
if [ "$TRIAL_OK" = 1 ]; then
  run L2_top500_jev/run1_seed42 --artifacts-dir data/corridor/l2_top500_jev $L2 --seed 42
else
  echo "SKIPPED L2_top500_jev: trial failed, see data/memcheck/l2_top500_trial/summary.txt"
fi
echo "$(date '+%F %T') QUEUE DONE"
