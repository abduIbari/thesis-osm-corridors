"""How do the scores change when one city is left out, and would the same versions be chosen?

Reads city_scores.csv, no training. A score is the geometric mean over the cities of a fold, then over the five folds,
and the mean over the seeds. Prints the link RMSSE of the baseline and of each level with all cities and without each
city, then the validation RMSSE of every version of Levels 2 and 3 with and without Midden-Delfland.

    python3 -I bus-embeddings/thesis/checks/scores_without_city.py   # from ~/thesis, seconds
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from city_table import BASELINE, CITIES, LEVELS, load_scores, score  # noqa: E402
from common import L2_KEPT, L2_TOPS, L3_VERSIONS, region_split  # noqa: E402

MIDDEN_DELFLAND = "GM1842"
VERSIONS = {
    "Level 2": [f"L2_top{n}_{kept}" for n in L2_TOPS for kept in L2_KEPT],
    "Level 3": [f"L3_{v}" for v in L3_VERSIONS],
}


def main():
    scores, split = load_scores(), region_split()
    for name, subset in (("val", "val_spatial"), ("test", "test_spatial")):
        print(f"\n{subset}, link RMSSE (gap to the baseline)")
        for left_out in [None, *split[name]]:
            without = () if left_out is None else (left_out,)
            base = score(scores[BASELINE], subset, without)
            line = f"{'all cities' if left_out is None else 'without ' + CITIES[left_out]:24s} Baseline {base:.4f}"
            for level, setup in LEVELS.items():
                value = score(scores[setup], subset, without)
                line += f" | {level} {value:.4f} ({value - base:+.4f})"
            print(line)

    print("\nversions, validation RMSSE with all cities and without Midden-Delfland")
    for level, setups in VERSIONS.items():
        for setup in setups:
            runs = scores[setup]
            every, rest = score(runs, "val_spatial"), score(runs, "val_spatial", (MIDDEN_DELFLAND,))
            print(f"{setup:16s} {len(runs)} seed(s)  {every:.4f}  {rest:.4f}")
        # The versions with three seeds are compared by their means, as in the thesis
        full = [s for s in setups if len(scores[s]) == 3]
        for label, without in (("all cities", ()), ("without Midden-Delfland", (MIDDEN_DELFLAND,))):
            best = min(full, key=lambda s: score(scores[s], "val_spatial", without))
            print(f"  {level}, lowest of the versions with three seeds, {label}: {best}")


if __name__ == "__main__":
    main()
