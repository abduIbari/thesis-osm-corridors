# Rebuilding every input of every training run

Goal: rebuild every feature input from the raw files, byte for byte the same as in `data/` (section 5 checks this),
and rerun training with the same commands. Training results repeat exactly on this PC (section 5, last point); on
another machine that is not confirmed. All commands run from `~/thesis`. Anything marked "not confirmed" was not tested for this document. Dates and times come from
`notes/progress.md`. The PC is a desktop with an RTX 3060, WSL2 on Ubuntu 24.04, WSL capped at 12 GB RAM.

```
raw inputs ──> 1. corridors ──> 2. level 1 ──> 3. level 2 ──> 4. level 3 ──> 5. add_columns ──> 6. stop_circles
(section 1)   (cut, build)     (per city)    (tags, OpenJev,  (Hex2vec,     (graph folders)    (experiment C)
                                              kept, build)     6 versions)                          │
                                                                                 7. train <─────────┘
```

## 0. Rules while a training run is going

A training run uses almost all 12 GB. The scripts below have these peaks (from `progress.md`, measured on this PC):

| Step | Peak RAM | Safe during training? |
| --- | --- | --- |
| `corridors.py cut` (osmium extract) | 3.6 GB | **No** |
| `corridors.py build`, `level1.py` | 0.6 GB (Rotterdam) | Yes |
| `level2.py count` | 0.56 GB (Delft), 0.74 GB (Rotterdam) | Yes |
| `level3.py hexagons`, `count`, `train` res 8 and 9 | 0.3 to 1.6 GB | Yes |
| `level3.py train` res 10 | 4.2 GB (jev), 7.2 GB (all) | **No** |
| `level3_check.py` res 10 all | 9.1 GB | **No** |
| `stop_circles.py count` | 1.1 to 1.6 GB (3 big cities), under 0.45 GB others | Yes (it ran during a run) |
| `jev_score.py score` | 8.7 GB GPU, 9.3 GB RAM (test run) | **No** |
| Horn's preprocessing | 2.2 GB | No |

The project's cap while training is about 2 GB. Anything above it waits until the queue is empty.

## 1. Inputs

| Input | Where | Where it came from |
| --- | --- | --- |
| Graph per city: `nodes_link.csv`, `nodes_stop.csv`, `edges.csv` (18 cities, 6,223 links, 3,822 stops) | `data/artifacts/<GM>/` | Horn's `build_graph` output, sent by Horn and Rahul Mondal on 2026-10-29. Not rebuilt: that needs Valhalla, Overpass and GTFS |
| Valhalla cache, one JSON per link (6,223 files, 59 MB) | `data/cache/bus-embeddings/valhalla/` | Same delivery. File name is the first 16 hex characters of `sha256("%.6f,%.6f\|%.6f,%.6f\|bus")` of the two stop coordinates. 14,429 unused files are in `data/cache_unused/valhalla/` |
| Ride CSVs, 18 per kind | `travel_time/`, `dwell_time/` (17 GB, 13 GB) | Zenodo "A Benchmark Dataset for Bus Travel and Dwell Time Prediction", https://zenodo.org/records/20413215 (v2) |
| GTFS NL 2025-03-05, GISCO census | `data/gtfs/`, `data/census/` | Same delivery. Only needed to rebuild the graph, which is skipped |
| Preprocessed rides | `data/preprocessed/{travel,dwell}_times.parquet` | Made from the ride CSVs, see below |
| OSM file | `data/osm/netherlands-260101.osm.pbf` | https://download.geofabrik.de/europe/netherlands-260101.osm.pbf |
| Horn's osmnx cache (144 Overpass responses, 1.3 GB, amenity, shop and landuse) | `data/cache/bus-embeddings/osmnx/` | Fetched by Horn's code on 8 to 19 May 2026, delivered with the graph files (delivery not confirmed). Only experiment C needs it. It cannot be refetched, because the Overpass data has changed since |
| OpenJev weights | `data/models/OpenJev-4B-36871324/` | Hugging Face `alanhuangya/OpenJev-4B`, commit `368713247ad2a50d56542b4d812823626eb504e7` (`SOURCE.txt`, fetched 2026-11-15). Only needed to rescore |
| OpenJev scores | `data/corridor/level2/2_openjev/scores/v1.csv`, `hand_labels.csv` | Made on this PC. **Frozen input**, see section 5 |

`inputs.sha256` (in this folder) has the SHA-256 of every file above that is not rebuilt: the OSM file, the 18 graph
folders, the 6,223 Valhalla and 144 osmnx files, both parquet files and the frozen `2_openjev` folder (computed
2026-12-06). From `~/thesis`, `sha256sum -c --quiet bus-embeddings/thesis/inputs.sha256` prints only files that
differ (about 4 GB to read). The ride CSVs are not in it: Zenodo shows an MD5 for each of its files.

The OSM file (ADR `0001-osm-snapshot-geofabrik-2026-01-01.md`):

| | |
| --- | --- |
| Size | 1,369,272,852 bytes |
| SHA-256 | `1a3fd3044e18768fdb7018164837d0a8b6e7e6fc31c5792aa0ccbf77b10aad3e` (computed 2026-12-06) |
| `osmium fileinfo` timestamp | 2026-01-01T21:21:30Z, replication sequence 4651 |
| File date on disk | 2026-01-02 (Geofabrik's "last modified") |

Check it with `sha256sum data/osm/netherlands-260101.osm.pbf` and
`thesis/.venv/bin/osmium fileinfo data/osm/netherlands-260101.osm.pbf`. Geofabrik keeps only recent files, so the
download link may stop working. Keep the local copy.

**Preprocessing the rides** (Horn's `preprocess_data`, with the student's memory patch; without it The Hague alone
needs about 22 GB). It filters rides to 0.8 to 10 times the freeflow time, drops dwells at terminus stops and over
120 s. All 18 cities took 8 min 27 s at 2.16 GB peak and gave 78,945,865 travel and 83,274,774 dwell rows:

```sh
bus-embeddings/.venv/bin/python -m bus_embeddings.cli.preprocess_data \
  --travel-times-dir travel_time --dwell-times-dir dwell_time \
  --artifacts-dir data/artifacts --output-dir data/preprocessed
```

The flags are from the script's `argparse`. The exact command line that made the files on disk is not recorded
(`data/preprocessed/run.log` has only the log). Not confirmed.

## 2. Installs

| Install | Python | Create | List |
| --- | --- | --- | --- |
| Horn's `bus-embeddings/.venv` | 3.11.15, torch 2.7.0+cu128 | `cd bus-embeddings && uv sync` | `uv.lock` |
| `thesis/.venv` | 3.11.15 | `uv venv --python 3.11 thesis/.venv` then `uv pip install --python thesis/.venv/bin/python -r thesis/envs/requirements.txt` | `thesis/envs/requirements.txt` (full freeze, 14 packages) |
| `~/thesis/envs/l3` | 3.11.15, torch 2.7.0+cpu, srai 0.10.2, h3 4.5.1 | `uv venv --python 3.11 envs/l3` then `uv pip install --python envs/l3/bin/python -r bus-embeddings/thesis/envs/requirements-l3.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match` | `thesis/envs/requirements-l3.txt` (222 lines, made from `.in`) |
| `thesis/.venv-circles` | 3.11.15 | `uv venv --python 3.11 thesis/.venv-circles` then `uv pip install ... -r thesis/envs/requirements-circles.txt` | `thesis/envs/requirements-circles.txt` (osmnx 2.0.7, geopandas 1.1.1, shapely 2.1.2) |
| `thesis/features/jev/.venv` | 3.12 | see below | `thesis/features/jev/requirements.txt` (64 packages) |

The `uv pip install` lines for the first, third and fourth rows follow the files' own headers and the pyvenv.cfg of
the existing installs (uv 0.11.31). Re-running them on a new machine is not confirmed. `requirements-l3.txt` is the
list to install; the `.in` file is what it was compiled from.

**osmium-tool 1.16.0.** Only `corridors.py cut` calls the osmium command line tool, found at
`thesis/.venv/bin/osmium`. `level1.py` and `level2.py` read the files with the pip package. It is not a pip package (the pip package `osmium` 4.3.2 in `requirements.txt` is a Python
reader and is a different thing). There was no sudo on this PC, so on 2026-11-09 the two Ubuntu 24.04 packages were
unpacked into the venv:

```sh
V=$PWD/thesis/.venv                        # from the repository root
mkdir -p $V/opt/deb && cd $V/opt/deb
apt download osmium-tool libboost-program-options1.83.0   # versions used: 1.16.0-1build1, 1.83.0-2.1ubuntu3.2
for d in *.deb; do dpkg-deb -x "$d" $V/opt; done
cd - >/dev/null
cat > $V/bin/osmium <<'EOF'
#!/bin/sh
D="$(dirname "$(readlink -f "$0")")/../opt/usr"
LD_LIBRARY_PATH="$D/lib/x86_64-linux-gnu" exec "$D/bin/osmium" "$@"
EOF
chmod +x $V/bin/osmium
thesis/.venv/bin/osmium --version     # osmium version 1.16.0, libosmium 2.20.0
```

The `.deb` files and the wrapper are the ones on disk. The `apt download` step is my reconstruction from
`progress.md` ("unpacked from Ubuntu's packages") and was not run again. With sudo, `apt install osmium-tool` is the
simpler route and `OSMIUM` in `corridors.py` can point to it.

**CPU torch for `envs/l3`.** The pin is `torch==2.7.0+cpu` from `https://download.pytorch.org/whl/cpu`. The model has
about 200k weights, so the GPU is not needed and stays free for training.

**OpenJev (`features/jev/.venv`).** Only needed for `jev_score.py score`. The old install was removed with the
level 2 worktree, so this is the recipe from the log (2026-11-15), not tested again:

```sh
uv venv --python 3.12 bus-embeddings/thesis/features/jev/.venv
uv pip install --python bus-embeddings/thesis/features/jev/.venv/bin/python --no-build \
  -r bus-embeddings/thesis/features/jev/requirements.txt
```

`wev-ai` 0.2.2 comes from its PyPI wheel (sha256 `001868f6889de4c65669f28dd9af716b2dd880966db6a4e15d52567bdb1bb8f1`,
wheels only). The requirements file pins torch 2.15.0 with CUDA 13 packages, so the NVIDIA driver must support CUDA
13 (not confirmed for the current driver). Every run goes through the fence, `features/jev/run_fenced.sh`: it uses
`unshare -r -n -m` (no network, empty `~/.ssh` and `~/.config/gh`, GPU still visible) and sets `HF_HUB_OFFLINE=1`.

## 3. Features, level by level

Variables used below:

```sh
cd ~/thesis
T=bus-embeddings/thesis
PY=$T/.venv/bin/python
PY3=envs/l3/bin/python
CITIES=$(ls data/artifacts)        # the 18 GM codes
```

### 3.1 Corridors and level 1 (all 18 cities)

One script per city: cut the OSM piece, build the corridors, build level 1, check against Horn's stop columns. Output
and peak RAM go to `data/corridor/logs/<GM>.log`.

```sh
sh $T/features/build_corridor_features.sh GM0599 GM0518      # biggest first, to see the peak
sh $T/features/build_corridor_features.sh $(ls data/artifacts | grep -v -e GM0599 -e GM0518)
```

| Step | Time and peak (Rotterdam GM0599) |
| --- | --- |
| `corridors.py cut` | 9.9 s, 3.6 GB. Never during training |
| `corridors.py build` | 0.9 s, 0.12 GB |
| `level1.py build` | 9.6 s, 0.64 GB |
| `level1.py check` | 15.7 s, 0.64 GB |

The first 13 cities (8 training, 5 val) took 2.4 min in total on 2026-11-12. The 5 test cities were added later, and
their time was not logged. Per city, the logs are in `data/corridor/logs/`. Writes `data/osm/cities/<GM>.osm.pbf`,
`data/corridor/geometry/<GM>/`, `data/corridor/features/<GM>/level1.csv`.

### 3.2 Level 2 (tags, OpenJev filter, four versions)

```sh
for c in $CITIES; do $PY -I $T/features/level2.py count $c; done     # tag counts, 18 cities
$PY -I $T/features/level2.py tags        # pool the 8 training cities, 2,116 candidates
$PY -I $T/features/level2.py context     # what kind of object carries each candidate
```

`count` for the 8 training cities took about 2 min (Delft 0.56 GB, Rotterdam 0.74 GB). Times for `tags`, `context`
and `build` were not logged. Next the OpenJev score. Skip it unless you want to rescore, because
`scores/v1.csv` is a frozen input (section 5):

```sh
J=$T/features/jev; O=data/corridor/level2/2_openjev
sh $J/run_fenced.sh score --prompt 1 --only $O/hand_labels.csv --out $O/tests/v1.csv   # 40-tag test, 31 s
sh $J/run_fenced.sh score --prompt 1 --out $O/scores/v1.csv                            # all candidates, about 3 min, 8.7 GB GPU
python3 -I $T/features/jev_score.py check $O/tests/v1.csv
```

Then the kept lists and the four versions (cut-off 0.3 for `jev`; `all` means no filter):

```sh
python3 -I $T/features/jev_score.py kept $O/scores/v1.csv      # 3_kept/jev.csv (1,187 tags) and all.csv (2,116)
for top in 100 500; do for name in jev all; do
  $PY -I $T/features/level2.py build --top $top --name $name
done; done
```

`build` writes `level2_top<N>_<name>.csv` (64 columns) for all 18 cities, plus the scaling and PCA in
`data/corridor/level2/4_builds/top<N>_<name>/`. Top 100 with `jev` keeps 96.0% of the variation in 64 numbers.

### 3.3 Level 3 (Hex2vec, six versions)

Needs the 2,116 candidate list from 3.2 (`3_kept/`). Use the L3 install, and never during a training run for res 10:

```sh
sh $T/features/build_level3.sh 9:jev 9:all 10:jev 10:all 8:jev 8:all
```

For each resolution `hexagons` and `count` run once, then for each version `train` and `level3_check.py`. Logs and peaks
are in `data/corridor/level3/logs/`:

| Step | Res 8 | Res 9 | Res 10 |
| --- | --- | --- | --- |
| `hexagons` | not logged | 9 s, 0.3 GB | 18 s, 0.45 GB |
| `count` | 219 s, 0.93 GB | 232 s, 0.97 GB | 233 s, 1.05 GB |
| `train` jev | 19 s, 0.7 GB | 170 s, 1.2 GB | 944 s, 4.2 GB |
| `train` all | 28 s, 0.8 GB | 146 s, 1.6 GB | 893 s, 7.2 GB |
| `level3_check.py` | 2 s, 0.3 GB | 3.4 s, 0.8 GB (all) | 22 s, 9.1 GB (all) |

Check 3 of `level3_check.py` (Delft clusters) fails for every version except `res9_all`. The log says to judge those
by the map. The check also writes `notes/maps/l3_<version>_delft.html`.

Training is repeatable on one machine since 2026-12-01. SRAI's pair order depended on Python's string hashing, and
`level3.py` now sorts the pairs. Two runs then give identical vectors.

### 3.4 Graph folders (`add_columns`)

Copies Horn's graph folder and appends one level's columns. Needs the features of all 18 cities. It takes under a
second per level (0.2 s for l1) and stops before writing if any check fails.

```sh
$PY -I $T/graph/add_columns.py l1
for v in top100_jev top100_all top500_jev top500_all; do $PY -I $T/graph/add_columns.py l2_$v; done
for v in res8_jev res8_all res9_jev res9_all res10_jev res10_all; do $PY -I $T/graph/add_columns.py l3_$v; done
```

Writes `data/corridor/l1/`, `l2_*/`, `l3_*/`, each with 18 city folders.

### 3.5 Stop circles (experiment C)

Horn's stop features recounted with a 200 m circle, from his cached May 2026 downloads, with the internet blocked
(a cache miss stops the script). Needs section 3.4 done for `l1` and `l2_top100_jev`:

```sh
PYC=$T/.venv-circles/bin/python
for c in $CITIES; do $PYC -I $T/graph/stop_circles.py count $c; done
$PYC -I $T/graph/stop_circles.py compare      # the 500 m recount must equal Horn's columns: "ALL MATCH"
$PYC -I $T/graph/stop_circles.py write artifacts l1 l2_top100_jev
```

`write` with no names also writes the six level 3 copies, which exist only if their graph folders do. The folders on
disk hold just the three above. Writes `data/circle200/`. `READY` in that folder was written by the input check of
a one-off input check on 2026-11-21 (Horn's graph code on all three folders: link inputs, edges and the 7 other stop
inputs identical, the 18 circle inputs changed; `notes/progress.md`). That script was not kept. To rebuild, run
`compare`, check its "ALL MATCH", and `touch data/circle200/READY` by hand: the experiment C queue waits for it. The check passed on 2026-11-21: the 12
POI counts equal Horn's exactly, the 8 land-use shares differ by at most 5e-12.

## 4. Training

Training always runs from the `main` checkout, through `thesis/runs/run_logged.py`. It writes the log, `metrics.json`,
checkpoints and a `summary.md` into `data/runs/<level>/run<N>_seed<S>/attempt_<M>/`, stops if free RAM plus swap falls
below 1 GB, and retries up to 3 times. Start a run by asking Claude to use the project skill `run-training`
(`.claude/skills/run-training/SKILL.md`). It does the pre-flight checks, the column check and a trial first.

On another machine, edit the fixed `/home/abdulbari/thesis` in three places: `ROOT` in `runs/run_logged.py`,
`runs/trial_run.py` and `pages/corridor_map.py` (and the default of `DATA` in `common.py`, or set `THESIS_DATA`).

Which code: `main` at its newest commit. The runs in `data/runs/` were made from several commits between `40a3083`
and `4f73ed2` (each `summary.md` names its own). Those commits differ only in switches that are off unless a run's
`--set` turns them on, and in comments: L0 gave identical scores on `40a3083`, `aa85894` and `9d6e7b6` (README.md,
"Changes in Horn's code"). Horn's untouched code is commit `b998af8`. By hand:

```sh
cd ~/thesis; T=bus-embeddings/thesis
R=data/runs/L1/run1_seed42; mkdir -p $R
setsid nohup bus-embeddings/.venv/bin/python $T/runs/run_logged.py $R \
  --artifacts-dir data/corridor/l1 \
  --travel-times-parquet data/preprocessed/travel_times.parquet \
  --dwell-times-parquet data/preprocessed/dwell_times.parquet \
  --model gat --seed 42 --set use-corridor-l1=true \
  > $R/runner.out 2>&1 < /dev/null &
```

The training arguments per setup, as in the `- Command:` line of each `summary.md` (all use `--model gat`, the two
parquet files and `--seed`; seeds are 42, 142, 242). `runs/run_logged.py` adds `--output-dir` itself:

| Setup | `--artifacts-dir` | `--set` |
| --- | --- | --- |
| L0 baseline | `data/artifacts` | none |
| L1 | `data/corridor/l1` | `use-corridor-l1=true` |
| L2 | `data/corridor/l2_top100_jev` (or `_top100_all`, `_top500_jev`, `_top500_all`) | `use-corridor-l2=true` |
| L3 | `data/corridor/l3_res9_jev` (any of the six) | `use-corridor-l3=true` |
| City balance | as the level | add `train-city-balance=equal` or `sqrt` |
| Experiment B, no stop circles | as the level | add the 12 `use-osm-poi-<category>=false` and `use-osm-landuse=false` (the full list is in `data/runs/L0_nocircle/run1_seed42/summary.md`) |
| Experiment C, 200 m | `data/circle200/artifacts`, `data/circle200/l1`, `data/circle200/l2_top100_jev` | as the level |

A run takes 85 to 140 min, peaks at about 10.3 to 10.8 GB RAM plus 9 GB swap, and uses 1.2 GB GPU. A trial first:
`bus-embeddings/.venv/bin/python $T/runs/trial_run.py SUMMARY_FILE --artifacts-dir ... --set ...` (1 epoch per fold,
30 min, no scores kept). The number to reproduce is the L0 test-spatial link RMSSE 0.927 (`L0/run1_seed42`: 0.9266).
The scores of every other run, to compare a rerun with, are in `data/runs/README.md` (one row per run).
Do not start a rebuild step marked "No" in section 0 while a run is going.

## 5. Checking a rebuild without retraining

One command rebuilds sections 3.1 to 3.5 into an empty scratch folder with the code of the checkout it sits in, then
compares every feature folder and graph folder byte by byte with `data/`. The real data is only read. About an hour
(res 10 Hex2vec is most of it), peak about 9 GB, so never during a training run. Use a folder with about 5 GB free:

```sh
cd ~/thesis
sh bus-embeddings/thesis/tools/rebuild_check.sh /home/abdulbari/scratch/rebuild    # any empty folder
```

It links the inputs in (`artifacts`, `cache`, `models`, the OSM file), copies the frozen `2_openjev` folder, and
builds a small root in the scratch folder where `bus-embeddings` is the checkout and `data` is the scratch data, so
every relative path in the scripts runs that code and writes there. It does not rescore with OpenJev. Logs, `README.md`
and `READY` are left out of the comparison (timings, dates, hand-written). It prints `same: <folder>` per folder and
`ALL SAME` at the end. The script's own lines are the exact steps.

To check a single file: `cmp a b`. Code changes (a cleanup, a move) are checked on their own with `tools/same_code.py`,
which needs no data. From the repository root (`~/thesis/bus-embeddings`):

```sh
python3 -I thesis/tools/same_code.py cbc74b8 thesis/level1.py=thesis/features/level1.py ... --all
```

Things that do not rebuild byte for byte, or were not tested:

- **OpenJev rescoring.** A different GPU may change the last digits of the scores, and a 0.3 cut-off can then move a
  tag. So `scores/v1.csv` is a frozen input and `kept` reads it. `v1.csv` also still holds 44 tags that a later rule
  dropped. They are ignored.
- **Hex2vec and PCA on another machine.** Repeatable on this PC. On another CPU or BLAS the last digits may differ
  (not tested).
- **`level3_check.py`, `pages/*` and `runs/*`** write to `<THESIS_DATA>/../notes/maps` or a fixed `~/thesis`. They do
  not touch the compared folders.
- **Model files** (`model.pt`, `hexagon_vectors.csv`) compare equal only if the same package versions are used.
  Not confirmed on a second machine.
- **Training runs** are not part of this check. Two runs of the same code and seed gave identical `metrics.json` and
  byte-identical `fold_*.pt` on this PC (`L0/run2_seed42` against `run1_seed42`).
