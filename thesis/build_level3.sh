#!/bin/sh
# Build level 3 versions one after another: hexagons and counts once per resolution, then Hex2vec,
# the checks and the Delft map per version. Run from ~/thesis, never during a training run. Each
# step's output and peak memory go to data/corridor/level3/logs/res<R>_<step>.log.
#
#   sh bus-embeddings-l3/thesis/build_level3.sh 9:jev 9:all 10:jev
set -e
PY=envs/l3/bin/python
T=bus-embeddings-l3/thesis
LOGS=data/corridor/level3/logs
mkdir -p $LOGS
step() {  # step <log name> <args...>
    log=$LOGS/$1.log; shift
    echo "$(date '+%F %T') $*"
    PYTHONUNBUFFERED=1 /usr/bin/time -f "peak %M KB, %e s" -a -o "$log" $PY -I "$@" > "$log" 2>&1
    tail -1 "$log"
}
for version in "$@"; do
    res=${version%%:*}; tags=${version#*:}
    [ -f data/corridor/level3/res$res/hexagons.csv ] || step res${res}_hexagons $T/level3.py hexagons --res $res
    [ -f data/corridor/level3/res$res/counts.csv ] || step res${res}_count $T/level3.py count --res $res
    step res${res}_${tags}_train $T/level3.py train --res $res --tags $tags
    step res${res}_${tags}_check $T/level3_check.py --version res${res}_$tags
done
echo "$(date '+%F %T') all done"
