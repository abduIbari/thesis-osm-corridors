#!/bin/sh
# Build level 3 versions one after another: hexagons and counts once per resolution, then Hex2vec,
# the checks and the Delft map per version. Run from ~/thesis, never during a training run. Each
# step's output and peak memory go to <data>/corridor/level3/logs/res<R>_<step>.log, where <data> is
# $THESIS_DATA if set (a scratch rebuild, REPRODUCE.md section 5), else data.
#
#   sh bus-embeddings/thesis/features/build_level3.sh 9:jev 9:all 10:jev
set -e
PY=envs/l3/bin/python
T=bus-embeddings/thesis/features  # this repository's thesis/features, as seen from ~/thesis (was the l3 worktree)
D=${THESIS_DATA:-data}
LOGS=$D/corridor/level3/logs
mkdir -p $LOGS
step() {  # step <log name> <args...>
    log=$LOGS/$1.log; shift
    echo "$(date '+%F %T') $*"
    PYTHONUNBUFFERED=1 /usr/bin/time -f "peak %M KB, %e s" -a -o "$log" $PY -I "$@" > "$log" 2>&1
    tail -1 "$log"
}
for version in "$@"; do
    res=${version%%:*}; tags=${version#*:}
    [ -f $D/corridor/level3/res$res/hexagons.csv ] || step res${res}_hexagons $T/level3.py hexagons --res $res
    [ -f $D/corridor/level3/res$res/counts.csv ] || step res${res}_count $T/level3.py count --res $res
    step res${res}_${tags}_train $T/level3.py train --res $res --tags $tags
    step res${res}_${tags}_check $T/level3_check.py --version res${res}_$tags
done
echo "$(date '+%F %T') all done"
