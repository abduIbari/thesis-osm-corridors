# thesis/

The student's code for the thesis "OSM corridor features for bus delay prediction". It sits on top of Alexander Horn's
`bus_embeddings` package. Who wrote what:

- `thesis/` (this folder): the student's.
- `src/` and `scripts/`: Horn's (his commits `e0373b0` and `b998af8`), except the student's changes in 8 files of
  `src/`. Each of those files starts with a comment that lists them, and the table under "Changes in Horn's code"
  below has them by commit.

Everything here is a script you run from `~/thesis`. Each script's top docstring has its exact commands.
`REPRODUCE.md` rebuilds every input of every training run, step by step.

## Pipeline

```mermaid
flowchart LR
  A[data/artifacts<br/>Horn's graph, 18 cities] --> C
  V[Valhalla cache<br/>one path per link] --> C
  P[netherlands-260101.osm.pbf] --> C[corridors.py<br/>cut, build]
  C --> L1[level1.py] & L2[level2.py<br/>+ jev_score.py] & L3[level3.py<br/>Hex2vec]
  L1 & L2 & L3 --> F[data/corridor/features/GM/*.csv]
  F --> AC[graph/add_columns.py]
  A --> AC
  AC --> G[data/corridor/l1, l2_*, l3_*<br/>graph folders]
  G --> T[Horn's train_embeddings<br/>via runs/run_logged.py]
  O[Horn's osmnx cache<br/>May 2026] --> SC[graph/stop_circles.py]
  SC --> T
  R[data/preprocessed<br/>ride parquet] --> T
```

## Folders and scripts

| Path | What it does | Install | Writes |
| --- | --- | --- | --- |
| `common.py` | Constants (corridor 100 m, level 2 and 3 versions), `DATA` path, reads `REGION_SPLIT` | any | nothing |
| `features/corridors.py` | `cut`: one OSM piece per city. `build`: each link's Valhalla path and 100 m corridor | `thesis/.venv` | `data/osm/cities/`, `data/corridor/geometry/<GM>/` |
| `features/level1.py` | Level 1: 12 POI counts per km and 8 land-use shares in the corridor. `check` compares with Horn's stop columns | `thesis/.venv` | `data/corridor/features/<GM>/level1.csv`, `pois.csv` |
| `features/level2.py` | Level 2: OSM tag counts per corridor, top 100 or 500 tags, PCA to 64 columns | `thesis/.venv` | `level2_counts.csv`, `level2_top<N>_<jev or all>.csv`, `data/corridor/level2/` |
| `features/jev_score.py` | OpenJev scores each candidate tag as a junk filter. `check` and `kept` need no model | `features/jev/.venv` for `score`, any `python3 -I` for `check` and `kept` | `data/corridor/level2/2_openjev/`, `3_kept/` |
| `features/jev/` | `requirements.txt` and `run_fenced.sh` (no network, no `~/.ssh`) for OpenJev | see below | nothing |
| `features/level3.py` | Level 3: H3 hexagons, tag counts, Hex2vec, one 64-number vector per link | `~/thesis/envs/l3` | `data/corridor/level3/`, `level3_res<R>_<jev or all>.csv` |
| `features/level3_check.py` | Six checks of a level 3 build and the Delft map | `envs/l3` | `checks.txt`, `notes/maps/l3_<version>_delft.html` |
| `features/build_corridor_features.sh` | Runs cut, build, level 1 build and check for the cities you name | `thesis/.venv` | `data/corridor/logs/<GM>.log` |
| `features/build_level3.sh` | Runs hexagons, count, train and check for the versions you name | `envs/l3` | `data/corridor/level3/logs/` |
| `graph/add_columns.py` | Copies Horn's graph folder and appends one level's columns to `nodes_link.csv` | `thesis/.venv` | `data/corridor/<level>/<GM>/` |
| `graph/stop_circles.py` | Experiment C: Horn's stop features recounted with a 200 m circle | `thesis/.venv-circles` | `data/circle200/` |
| `runs/run_logged.py` | Starts one training run with log, timing, memory stop and retries | Horn's `.venv` | `data/runs/<level>/run<N>_seed<S>/` |
| `runs/trial_run.py`, `runs/memtest.py` | One-epoch trial and memory test, no scores kept | Horn's `.venv` | `data/memcheck/` |
| `runs/city_scores.py`, `runs/paired_test.py`, `runs/check_city_balance.py` | Per-city scores from saved models, paired tests between setups, sampler checks | Horn's `.venv` | `city_scores.csv`, `data/runs/analysis/` |
| `pages/` | Map pages (`corridor_map`, `level1_map`, `l3_groups_map`, `hex_options_map`; the two `.html` files are their templates) | `thesis/.venv`, `envs/l3` for the last two | `notes/maps/` |
| `runs/queues/` | The queue scripts that started the training runs, kept as a record (old paths, don't run) | | |
| `runs/sampler_grid.py` | The sampler grid table: L0, L1, L2 under off, equal, sqrt, mean ± sd over 3 seeds | any `python3 -I` | prints only |
| `checks/training_range.py` | Links with corridor inputs outside the range of the training cities, and the distance to the nearest training link (Table H.1 of the thesis) | Horn's `.venv` | prints only |
| `checks/stop_circle_overlap.py` | Share of each corridor inside the 500 m circles around its two stops | Horn's `.venv` | prints only |
| `checks/scores_without_city.py` | Scores and chosen versions when one city is left out | any `python3 -I` | prints only |
| `checks/shared_roads.py` | Links of unseen cities whose corridor overlaps a training corridor | Horn's `.venv` | prints only |
| `checks/city_scores.csv`, `checks/city_table.py` | Scores per run, fold and city of 64 runs (all but the two repeats of the baseline), and the helper that reads them | | |
| `tools/same_code.py` | Checks that a cleanup changed no code | any Python 3.11+ | nothing |
| `tools/rebuild_check.sh` | Rebuilds every feature folder into a scratch folder and compares it byte by byte with `data/` | all of the above | the scratch folder |
| `envs/` | Install lists | | |
| `inputs.sha256` | SHA-256 of every input that is not rebuilt (`REPRODUCE.md`, section 1) | `sha256sum -c` | nothing |

## The five installs

| Install | Where | Python | Used for | List |
| --- | --- | --- | --- | --- |
| Horn's | `bus-embeddings/.venv` (`uv sync`) | 3.11 | training, `runs/` | `uv.lock`, `pyproject.toml` |
| Features | `thesis/.venv` (not in git) | 3.11 | levels 1 and 2, `corridors.py`, `add_columns.py` | `envs/requirements.txt` |
| L3 | `~/thesis/envs/l3` (outside the repo) | 3.11 | Hex2vec (SRAI, CPU torch) | `envs/requirements-l3.in`, `.txt` |
| Circles | `thesis/.venv-circles` (not in git) | 3.11 | `stop_circles.py` (Horn's osmnx versions) | `envs/requirements-circles.txt` |
| OpenJev | `thesis/features/jev/.venv` | 3.12 | `jev_score.py score` | `features/jev/requirements.txt` |

The OpenJev install does **not exist right now**. It was removed with the level 2 worktree. Its weights are still in
`data/models/OpenJev-4B-36871324`, and its scores are frozen in `data/corridor/level2/2_openjev/scores/v1.csv`.
Nothing needs a rebuild of the install unless you want to rescore. `REPRODUCE.md` says how.

`corridors.py` finds the `osmium` command at `thesis/.venv/bin/osmium`. That folder is not in git, so a new checkout
needs its own `thesis/.venv` (see `REPRODUCE.md`, section 2).

## Writing to a scratch folder

`common.py` reads the data folder from the environment variable `THESIS_DATA` (default `/home/abdulbari/thesis/data`).
Set it to a scratch folder to rebuild without touching the real data:

```sh
THESIS_DATA=/path/to/scratch/data bus-embeddings/thesis/.venv/bin/python -I bus-embeddings/thesis/features/level1.py build GM0503
```

Not covered by it: `runs/run_logged.py`, `runs/trial_run.py` and `pages/corridor_map.py` use a fixed `~/thesis`, and the
level 3 map and check pages write to `<THESIS_DATA>/../notes/maps`. The full check is one command,
`sh bus-embeddings/thesis/tools/rebuild_check.sh <empty folder>` from `~/thesis` (`REPRODUCE.md`, section 5).

## Checking that a cleanup changed no code

From the repository root (`~/thesis/bus-embeddings`), naming each moved file as `old path=new path`:

```sh
python3 -I thesis/tools/same_code.py cbc74b8 thesis/level1.py=thesis/features/level1.py
```

It compares each Python file with its version at a git revision, ignoring comments and docstrings, and names every
function that changed. Exit code 1 if anything differs. Full usage is in the script's docstring.

## Changes in Horn's code

All by the student, all in `src/bus_embeddings/`. Every training run's `summary.md` names the commit it ran from.

| Commit | Date | File | Change |
| --- | --- | --- | --- |
| `a157d9b` | 2026-11-05 | `cli/preprocess_data.py` | Memory patch: preprocessing writes its output piece by piece |
| `8d364b1` | 2026-11-05 | `data/loaders.py` | Memory patch: CSV readers that read piece by piece |
| `98d9f43` | 2026-11-09 | `data/proxy_task_dataset.py` | Memory patch: groups loaded from disk, time context in chunks, arrays freed early |
| `21f4c64` | 2026-11-09 | `training/metrics.py` | Memory patch: fewer copies in the seasonal naive scoring |
| `bd098d8` | 2026-11-09 | `cli/train_embeddings.py` | Memory patch: groups read from disk, test data loaded when needed |
| `f7ef9ff` | 2026-11-13 | `training/metrics.py` | Naive cache: the seasonal naive errors computed once per fold |
| `aa85894` | 2026-11-13 | `cli/train_embeddings.py` | Naive cache: the val naive errors reused across epochs |
| `935db8c` | 2026-11-14 | `features.py`, `training/config.py`, `utils/hetero_graph_utils.py` | Level 1 columns and the `use-corridor-l1` switch, off by default |
| `1f000e0` | 2026-11-20 | `features.py`, `training/config.py` | Level 2 columns and `use-corridor-l2` |
| `32074ea` | 2026-11-29 | `cli/train_embeddings.py`, `data/proxy_task_dataset.py`, `training/config.py` | The `train-city-balance` sampler switch (off, equal, sqrt), off by default |
| `75db35c`, `4d52663`, `4f73ed2` | 2026-12-04 to 12-06 | `features.py`, `training/config.py` | Level 3 columns and `use-corridor-l3`, then its six versions |

With every switch off, the patched code gives Horn's results: `L0/run1_seed42` reproduces the paper's test-spatial
link RMSSE (0.9266, paper 0.927). `L0/run2_seed42`, made after the naive cache, has a `metrics.json` identical to it
(all 437 values), and `L0/run5_seed42`, made after the sampler with it off, identical to run 2 (all 374 score values;
`data/runs/README.md`). The cleanup of 2026-12-06 changed only comments in `src/` (`tools/same_code.py`).

## How the result numbers are made

| Number | Made by | Where |
| --- | --- | --- |
| Scores per fold and their mean (RMSSE, MASE per subset) | Horn's `train_embeddings`, through `runs/run_logged.py` | `data/runs/<setup>/run<N>_seed<S>/attempt_<M>/metrics.json` |
| Scores per city, and "CHECK OK" (the per-city scores recombine to `metrics.json`) | `runs/city_scores.py`, from the saved models | `city_scores.csv` next to `metrics.json` |
| Paired differences between setups (seed × fold pairs, per city) | `runs/paired_test.py` | `data/runs/analysis/paired_tests.csv` and `.meta.txt` |
| Sampler grid | `runs/sampler_grid.py` | printed, copied into `notes/progress.md` (2026-12-02) |
| One row per run (commit, command, scores) | by hand from `summary.md` and `metrics.json` | `data/runs/README.md` |

Results are reported descriptively: differences, their spread over seeds and folds, and in how many folds and cities
a setup is better. `paired_test.py` also prints Wilcoxon p values and Holm's correction, for reference only: with 5
to 15 seed × fold pairs per comparison, which share their time windows, and some 30 comparisons, those p values are
weak evidence either way, so the thesis does not rest any claim on them. Since 2026-12-06 each comparison draws its
interval from its own generator, so a `paired_tests.csv` made before then differs only in `ci_low` and `ci_high`
(by at most 0.0026).

## Where to read more

| File | What |
| --- | --- |
| `notes/spec.md` | The plan and the code: five steps, levels, files changed in Horn's code |
| `notes/progress.md` | Dated log with numbers, times and decisions |
| `notes/GLOSSARY.md` | Terms: link, stop, corridor, Valhalla path, level 0 to 3 |
| `data/corridor/level2/README.md`, `data/circle200/README.md` | What the data folders hold |
