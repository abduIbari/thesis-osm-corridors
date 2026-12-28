"""City names and the scores per city, shared by the check scripts of this folder. Standard library only."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

CITIES = {
    "GM0281": "Tiel", "GM0503": "Delft", "GM0546": "Leiden", "GM0590": "Papendrecht", "GM0599": "Rotterdam",
    "GM0629": "Wassenaar", "GM1681": "Borger-Odoorn", "GM1950": "Westerwolde",
    "GM0047": "Veendam", "GM0059": "Achtkarspelen", "GM0518": "Den Haag", "GM1731": "Midden-Drenthe",
    "GM1842": "Midden-Delfland",
    "GM0312": "Bunnik", "GM0344": "Utrecht", "GM1690": "De Wolden", "GM1930": "Nissewaard",
    "GM1969": "Westerkwartier",
}  # fmt: skip
BASELINE = "L0"
LEVELS = {"Level 1": "L1", "Level 2": "L2_top100_jev", "Level 3": "L3_res9_all"}  # setup of each level in the thesis
FOLDS = range(1, 6)


def geometric_mean(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def load_scores():
    """RMSSE per setup, seed, subset, fold and city: scores[setup][seed][subset, fold][city]."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with open(Path(__file__).parent / "city_scores.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = row["subset"], int(row["fold"])
            scores[row["setup"]][int(row["seed"])][key][row["city"]] = float(row["rmsse"])
    return scores


def score(runs, subset, without=(), only=None):
    """Mean RMSSE over the seeds of one setup. Each run is the geometric mean over cities, then over the folds."""
    per_seed = []
    for run in runs.values():
        folds = []
        for fold in FOLDS:
            cities = {c: v for c, v in run[subset, fold].items() if c not in without and only in (None, c)}
            folds.append(geometric_mean(cities.values()))
        per_seed.append(geometric_mean(folds))
    return statistics.mean(per_seed)
