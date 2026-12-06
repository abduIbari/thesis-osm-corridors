#!/usr/bin/env bash
# Runs the four extra-seed runs one after another through run_logged.py.
# Stops the queue if a run ends with "All 3 attempts failed".
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"
L1ARGS="--artifacts-dir data/corridor/l1 --set use-corridor-l1=true"

run() {  # run <folder> <seed> <extra args...>
  local R=data/runs/$1 S=$2; shift 2
  mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON --seed "$S" "$@" \
    > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  sleep 60   # let RAM and swap settle before the next run
}

run L0/run3_seed142 142 --artifacts-dir data/artifacts
run L1/run2_seed142 142 $L1ARGS
run L0/run4_seed242 242 --artifacts-dir data/artifacts
run L1/run3_seed242 242 $L1ARGS
echo "$(date '+%F %T') QUEUE DONE"
