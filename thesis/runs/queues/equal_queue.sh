#!/usr/bin/env bash
# City balance "equal" (2026-11-30): L0, L1 and L2_top100_jev with --set train-city-balance=equal,
# seed 42 for all three first, then 142, then 242. 9 runs, one at a time, from main 9d6e7b6.
# The equal trial passed on 2026-11-29 (34.2 min, peak RAM 11.66 GB); L1 and L2 use the same code path.
# Then per-city scores for all 9.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat --set train-city-balance=equal"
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

N=1
for S in 42 142 242; do
  run L0_equal/run${N}_seed$S --artifacts-dir data/artifacts --seed $S
  run L1_equal/run${N}_seed$S --artifacts-dir data/corridor/l1 --set use-corridor-l1=true --seed $S
  run L2_top100_jev_equal/run${N}_seed$S --artifacts-dir data/corridor/l2_top100_jev --set use-corridor-l2=true --seed $S
  N=$((N + 1))
done

for R in $DONE; do
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
done
echo "$(date '+%F %T') QUEUE DONE"
