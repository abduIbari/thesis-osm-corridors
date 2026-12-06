#!/usr/bin/env bash
# Remaining sampler runs (2026-12-01, user's choice): L2_top100_jev sqrt seed 42, then seeds 142 and 242
# for L0, L1 and L2_top100_jev under equal and sqrt. 13 runs, one at a time, from main 9d6e7b6.
# Order: seed 142 complete before seed 242, so stopping early still leaves full seeds.
# Per-city scores right after each run (5 min), so a stopped queue leaves no run without them.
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

run L2_top100_jev_sqrt/run1_seed42 $L2 --set train-city-balance=sqrt --seed 42

N=2
for S in 142 242; do
  for B in equal sqrt; do
    run L0_$B/run${N}_seed$S $L0 --set train-city-balance=$B --seed $S
    run L1_$B/run${N}_seed$S $L1 --set train-city-balance=$B --seed $S
    run L2_top100_jev_$B/run${N}_seed$S $L2 --set train-city-balance=$B --seed $S
  done
  N=$((N + 1))
done
echo "$(date '+%F %T') QUEUE DONE"
