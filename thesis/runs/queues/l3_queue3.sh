#!/usr/bin/env bash
# Level 3, the full 3 x 2 grid (user, 2026-12-06): res8_jev and res10_all added, so every size (H3 res 8, 9, 10) has
# both tag lists (jev, all). Runs after l3_queue2.sh and replaces it; finished runs are skipped.
#   0. Wait until l3_queue2.sh (paused with data/runs/L3_PAUSE) has ended, then remove the pause file. Wait until
#      the thesis-l3 worktree has no uncommitted changes, so the new data comes from committed code.
#   1. Build res10_all and res8_jev from the worktree (Hex2vec, checks, link columns). Never alongside training:
#      the build runs here, between runs.
#   2. All six versions with the sampler off at seeds 42, 142, 242 (only the 6 new runs are left).
#   3. Winner = lowest mean val-spatial link RMSSE over the 3 seeds, of all six (data/runs/l3_winner.txt).
#   4. Winner: equal and sqrt at seeds 42, 142, 242; no stop circle and 200 m circle at seed 42.
# Pause: `touch data/runs/L3_PAUSE`. The queue stops before the next run starts (the running one finishes).
# Remove the file and restart this script to go on.
cd ~/thesis || exit 1
echo "$(date '+%F %T') queue 3 started"
OLD=$(pgrep -f "^bash data/runs/l3_queue2.sh")
if [ -n "$OLD" ]; then
  echo "$(date '+%F %T') waiting for l3_queue2.sh (pid $OLD) to end"
  while [ -e /proc/$OLD ]; do sleep 30; done
  rm -f data/runs/L3_PAUSE; echo "$(date '+%F %T') l3_queue2.sh ended; pause file removed"
fi
[ -f data/runs/L3_PAUSE ] && { echo "$(date '+%F %T') data/runs/L3_PAUSE is set: remove it to start"; exit 1; }
PY=bus-embeddings/.venv/bin/python
COMMON="--travel-times-parquet data/preprocessed/travel_times.parquet --dwell-times-parquet data/preprocessed/dwell_times.parquet --model gat"
NOCIRCLE=""   # the same flags as b_queue.sh
for k in food-drink shopping education healthcare transport finance entertainment sports-recreation tourism services worship other-amenity; do
  NOCIRCLE="$NOCIRCLE --set use-osm-poi-$k=false"
done
NOCIRCLE="$NOCIRCLE --set use-osm-landuse=false"

done_ok() {  # a run folder with a finished attempt that has scores
  ls data/runs/$1/attempt_*/metrics.json > /dev/null 2>&1
}

run() {  # run <folder> <extra args...>
  local R=data/runs/$1; shift
  if done_ok "${R#data/runs/}"; then echo "$(date '+%F %T') skip $R (already done)"; return; fi
  if [ -f data/runs/L3_PAUSE ]; then echo "$(date '+%F %T') PAUSED before $R (data/runs/L3_PAUSE)"; exit 0; fi
  mkdir -p "$R"
  echo "$(date '+%F %T') start $R"
  $PY bus-embeddings/thesis/run_logged.py "$R" $COMMON "$@" > "$R/runner.out" 2>&1 < /dev/null
  echo "$(date '+%F %T') end $R"
  if grep -q "attempts failed" "$R/summary.md"; then echo "QUEUE STOPPED: $R failed"; exit 1; fi
  echo "$(date '+%F %T') city scores $R"
  $PY bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
  sleep 60   # let RAM and swap settle before the next run
}

column_check() {  # column_check <graph folder>: all 64 L3 columns filled for all 18 cities
  $PY -I -c "
import csv, sys; sys.path.insert(0, 'bus-embeddings/src')
from bus_embeddings.features import FEATURE_GROUPS
from bus_embeddings.training.config import FEATURE_CONFIG, REGION_SPLIT
folder = sys.argv[1]; cols = FEATURE_GROUPS['use-corridor-l3']
assert FEATURE_CONFIG['use-corridor-l3'] is False
for city in [c for s in REGION_SPLIT.values() for c in s]:
    rows = list(csv.DictReader(open(f'{folder}/{city}/nodes_link.csv')))
    assert set(cols) <= set(rows[0]), city
    assert all(r[c] not in ('', 'nan') for r in rows for c in cols), city
print(f'{folder}: all {len(cols)} columns filled for all 18 cities')" "$1" || { echo "QUEUE STOPPED: column check failed for $1"; exit 1; }
}

# 1. Build the two new versions (skipped when their graph folder is there)
if [ -n "$(git -C bus-embeddings-l3 status --porcelain -- thesis src)" ]; then
  echo "$(date '+%F %T') waiting for the thesis-l3 changes to be committed"
  while [ -n "$(git -C bus-embeddings-l3 status --porcelain -- thesis src)" ]; do sleep 60; done
fi
echo "$(date '+%F %T') building from thesis-l3 $(git -C bus-embeddings-l3 log --oneline -1)"
for RT in 10:all 8:jev; do V=res${RT%%:*}_${RT#*:}
  [ -f data/corridor/l3_$V/GM0503/nodes_link.csv ] && { echo "$(date '+%F %T') l3_$V already built"; continue; }
  sh bus-embeddings-l3/thesis/build_level3.sh $RT || { echo "QUEUE STOPPED: build of $V failed"; exit 1; }
  envs/l3/bin/python -I bus-embeddings-l3/thesis/add_columns.py l3_$V > data/corridor/level3/logs/add_columns_$V.log 2>&1 ||
    { echo "QUEUE STOPPED: add_columns l3_$V failed"; exit 1; }
  tail -1 data/corridor/level3/logs/add_columns_$V.log
done
sleep 60

# 2. Sampler off, 3 seeds, all six versions
for V in res8_jev res8_all res9_jev res9_all res10_jev res10_all; do column_check data/corridor/l3_$V; done
for S in 42 142 242; do
  N=$([ $S = 42 ] && echo 1 || ([ $S = 142 ] && echo 2 || echo 3))
  for V in res8_jev res8_all res9_jev res9_all res10_jev res10_all; do
    run L3_$V/run${N}_seed$S --artifacts-dir data/corridor/l3_$V --set use-corridor-l3=true --seed $S
  done
done

# 3. Winner by the mean over the 3 seeds
W=$($PY -I -c "
import glob, json, statistics
score = {}
for v in ('res8_jev', 'res8_all', 'res9_jev', 'res9_all', 'res10_jev', 'res10_all'):
    s = []
    for run in ('run1_seed42', 'run2_seed142', 'run3_seed242'):
        m = sorted(glob.glob(f'data/runs/L3_{v}/{run}/attempt_*/metrics.json'))[-1]
        s.append(json.load(open(m))['aggregate']['val_spatial/link/rmsse'])
    score[v] = s
w = min(score, key=lambda v: statistics.mean(score[v]))
with open('data/runs/l3_winner.txt', 'w') as f:
    for v, s in score.items():
        print(f'{v} val-spatial link RMSSE mean {statistics.mean(s):.4f} sd {statistics.stdev(s):.4f}, seeds', *(f'{x:.4f}' for x in s), file=f)
    print(f'winner: {w}', file=f)
print(w)") || { echo "QUEUE STOPPED: could not pick the winner"; exit 1; }
echo "$(date '+%F %T') sampler-off scores:"; cat data/runs/l3_winner.txt
L3="--artifacts-dir data/corridor/l3_$W --set use-corridor-l3=true"

# 4. Winner's grid
for B in equal sqrt; do
  for S in 42 142 242; do
    N=$([ $S = 42 ] && echo 1 || ([ $S = 142 ] && echo 2 || echo 3))
    run L3_${W}_$B/run${N}_seed$S $L3 --set train-city-balance=$B --seed $S
  done
done
run L3_${W}_nocircle/run1_seed42 $L3 $NOCIRCLE --seed 42

# 200 m stop circle: copy of the winner's folder with the 200 m stop columns (main's stop_circles.py, between runs)
if [ ! -d data/circle200/l3_$W ]; then
  grep -q "\"$W\"" bus-embeddings/thesis/stop_circles.py || { echo "QUEUE STOPPED: main's stop_circles.py doesn't know $W yet (merge thesis-l3)"; exit 1; }
  bus-embeddings/thesis/.venv-circles/bin/python -I bus-embeddings/thesis/stop_circles.py write l3_$W || { echo "QUEUE STOPPED: stop_circles.py write l3_$W failed"; exit 1; }
  for G in data/artifacts/GM*; do C=$(basename $G)
    cmp -s data/corridor/l3_$W/$C/nodes_link.csv data/circle200/l3_$W/$C/nodes_link.csv &&
    cmp -s data/circle200/artifacts/$C/nodes_stop.csv data/circle200/l3_$W/$C/nodes_stop.csv &&
    cmp -s data/artifacts/$C/edges.csv data/circle200/l3_$W/$C/edges.csv || { echo "QUEUE STOPPED: data/circle200/l3_$W/$C differs"; exit 1; }
  done
  echo "$(date '+%F %T') data/circle200/l3_$W written and checked"
fi
column_check data/circle200/l3_$W
run L3_${W}_200m/run1_seed42 --artifacts-dir data/circle200/l3_$W --set use-corridor-l3=true --seed 42
echo "$(date '+%F %T') QUEUE DONE"
