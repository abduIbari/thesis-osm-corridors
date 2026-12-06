#!/bin/sh
# Rebuild every feature folder into an empty scratch folder with this checkout's code, then compare it byte by
# byte with the real data (REPRODUCE.md section 3, checked as in section 5). The real data is only read.
#
# Run from ~/thesis, never during a training run (72 min and a 9.1 GB peak on 2026-12-06, ALL SAME):
#
#   sh bus-embeddings/thesis/tools/rebuild_check.sh /path/to/empty/folder
#
# The checkout must have thesis/.venv and thesis/.venv-circles (in a worktree, links to the main checkout's are
# fine). The OpenJev scores are not redone: 2_openjev is copied in as a frozen input. Prints "same: <folder>" for
# each folder that matches, the differences otherwise, and "ALL SAME" at the end if every folder matches.
set -e
[ -d data/artifacts ] || { echo "run from ~/thesis"; exit 2; }
[ -n "$1" ] || { echo "usage: sh $0 SCRATCH"; exit 2; }
REAL=$(pwd)/data
ENVS=$(pwd)/envs
CODE=$(cd "$(dirname "$0")/../.." && pwd)
for need in $CODE/thesis/.venv/bin/python $CODE/thesis/.venv/bin/osmium $CODE/thesis/.venv-circles/bin/python \
            $ENVS/l3/bin/python $REAL/osm/netherlands-260101.osm.pbf $REAL/corridor/level2/2_openjev/scores/v1.csv; do
    [ -e $need ] || { echo "missing $need (see REPRODUCE.md section 2)"; exit 2; }
done
mkdir -p "$1"
S=$(cd "$1" && pwd)
[ -z "$(ls -A "$S")" ] || { echo "$S is not empty"; exit 2; }

# Inputs: linked or copied in. Everything else is built fresh.
mkdir -p $S/data/osm $S/data/corridor/level2 $S/root $S/notes/maps  # level3_check.py writes <data>/../notes/maps
for d in artifacts cache models; do ln -s $REAL/$d $S/data/$d; done
ln -s $REAL/osm/netherlands-260101.osm.pbf $S/data/osm/
cp -r $REAL/corridor/level2/2_openjev $S/data/corridor/level2/
# A root where bus-embeddings is this checkout and data is the scratch data, so the relative paths in the
# scripts run this code and write only into the scratch folder.
ln -s $CODE $S/root/bus-embeddings
ln -s $ENVS $S/root/envs
ln -s $S/data $S/root/data
cd $S/root
export THESIS_DATA=$S/data

T=bus-embeddings/thesis
PY=$T/.venv/bin/python
PYC=$T/.venv-circles/bin/python
CITIES=$(ls data/artifacts | grep '^GM')
say() { echo "$(date '+%F %T') $*"; }

say "3.1 corridors and level 1"
sh $T/features/build_corridor_features.sh $CITIES

say "3.2 level 2"
for c in $CITIES; do $PY -I $T/features/level2.py count $c > /dev/null; done
$PY -I $T/features/level2.py tags
$PY -I $T/features/level2.py context
python3 -I $T/features/jev_score.py kept data/corridor/level2/2_openjev/scores/v1.csv
for top in 100 500; do for name in jev all; do
    $PY -I $T/features/level2.py build --top $top --name $name
done; done

say "3.3 level 3"
sh $T/features/build_level3.sh 9:jev 9:all 10:jev 10:all 8:jev 8:all

say "3.4 graph folders"
$PY -I $T/graph/add_columns.py l1
for v in top100_jev top100_all top500_jev top500_all; do $PY -I $T/graph/add_columns.py l2_$v; done
for v in res8_jev res8_all res9_jev res9_all res10_jev res10_all; do $PY -I $T/graph/add_columns.py l3_$v; done

say "3.5 stop circles"
for c in $CITIES; do $PYC -I $T/graph/stop_circles.py count $c; done
$PYC -I $T/graph/stop_circles.py compare
$PYC -I $T/graph/stop_circles.py write artifacts l1 l2_top100_jev

say "compare"
bad=0
for d in osm/cities corridor/geometry corridor/features corridor/level2/1_candidates corridor/level2/3_kept \
         corridor/level2/4_builds corridor/level3 \
         corridor/l1 corridor/l2_top100_jev corridor/l2_top100_all corridor/l2_top500_jev corridor/l2_top500_all \
         corridor/l3_res8_jev corridor/l3_res8_all corridor/l3_res9_jev corridor/l3_res9_all \
         corridor/l3_res10_jev corridor/l3_res10_all circle200; do
    # Logs differ by timings and dates. README files and READY are written by hand or by the training queue.
    if diff -rq --exclude='*.log' --exclude=logs --exclude=README.md --exclude=READY $REAL/$d data/$d; then
        echo "same: $d"
    else
        bad=1
    fi
done
[ $bad = 0 ] && say "ALL SAME" || say "SOME DIFFER (listed above)"
