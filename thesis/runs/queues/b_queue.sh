#!/usr/bin/env bash
# Experiment B: the three levels with Horn's 500 m stop-circle features switched off, one after another.
cd ~/thesis || exit 1
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat --seed 42"
NOCIRCLE=""
for k in food-drink shopping education healthcare transport finance entertainment sports-recreation tourism services worship other-amenity; do
  NOCIRCLE="$NOCIRCLE --set use-osm-poi-$k=false"
done
NOCIRCLE="$NOCIRCLE --set use-osm-landuse=false"

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift; mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON $NOCIRCLE "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  sleep 60   # let RAM and swap settle before the next run
}

run L0_nocircle/run1_seed42 --artifacts-dir data/artifacts
run L1_nocircle/run1_seed42 --artifacts-dir data/corridor/l1 --set use-corridor-l1=true
run L2_top100_jev_nocircle/run1_seed42 --artifacts-dir data/corridor/l2_top100_jev --set use-corridor-l2=true
echo "$(date '+%F %T') QUEUE DONE"
