#!/usr/bin/env bash
# Rest of seeds_queue.sh after the pause of 2026-12-01 (start only when the user asks):
# L2_top100_jev sqrt seed 142, then seed 242 for L0, L1, L2_top100_jev under equal, then sqrt.
# 7 runs, one at a time, from main. Per-city scores right after each run.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"
L0="--artifacts-dir data/artifacts"
L1="--artifacts-dir data/corridor/l1 --set use-corridor-l1=true"
L2="--artifacts-dir data/corridor/l2_top100_jev --set use-corridor-l2=true"

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
  sleep 60   # let RAM and swap settle before the next run
}

run L2_top100_jev_sqrt/run2_seed142 $L2 --set train-city-balance=sqrt --seed 142
for B in equal sqrt; do
  run L0_$B/run3_seed242 $L0 --set train-city-balance=$B --seed 242
  run L1_$B/run3_seed242 $L1 --set train-city-balance=$B --seed 242
  run L2_top100_jev_$B/run3_seed242 $L2 --set train-city-balance=$B --seed 242
done
echo "$(date '+%F %T') QUEUE DONE"
