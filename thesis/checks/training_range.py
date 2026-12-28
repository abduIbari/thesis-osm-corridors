"""Do the unseen cities have corridor inputs outside the range of the training cities?

Uses the corridor inputs only, no training and no model. The inputs are prepared with the baseline's own code: the
columns of the level, log(1 + x) where the baseline applies it, then scaling with the mean and standard deviation of
the training cities. Prints for each level and city:

  outside   share of links with at least one input above the largest or below the smallest value of all training links
  distance  median Euclidean distance, over the scaled inputs, from a link to its nearest training link
            (for a training city: to the nearest link of the other training cities)
  gap       RMSSE of the level minus that of the baseline, mean of three seeds (from city_scores.csv)

Then it prints which inputs lie outside in the test cities, and for how many inputs the smallest training value is zero.

    bus-embeddings/.venv/bin/python -I bus-embeddings/thesis/checks/training_range.py   # from ~/thesis, about a minute
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1]), str(Path(__file__).parents[2] / "src")]
from bus_embeddings.features import FEATURE_GROUPS  # noqa: E402
from bus_embeddings.training.config import REGION_SPLIT  # noqa: E402
from bus_embeddings.utils.hetero_graph_utils import (  # noqa: E402
    EXCLUDE_FEATURES,
    LOG_TRANSFORM_FEATURES,
    apply_normalize,
    normalize,
)
from city_table import BASELINE, CITIES, LEVELS, load_scores, score  # noqa: E402
from common import DATA  # noqa: E402

INPUTS = {  # graph folder in data/corridor, feature group of the baseline's config
    "Level 1": ("l1", "use-corridor-l1"),
    "Level 2": ("l2_top100_jev", "use-corridor-l2"),
    "Level 3": ("l3_res9_all", "use-corridor-l3"),
}
SUBSET = {"val": "val_spatial", "test": "test_spatial"}


def link_inputs(folder, group, city):
    """The corridor inputs of a city's links, before scaling."""
    nodes = pd.read_csv(DATA / "corridor" / folder / city / "nodes_link.csv", low_memory=False)
    columns = [c for c in FEATURE_GROUPS[group] if c in nodes.columns and c not in EXCLUDE_FEATURES]
    inputs = nodes[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    for c in columns:
        if c in LOG_TRANSFORM_FEATURES:
            inputs[c] = np.log1p(inputs[c].clip(lower=0))
    return inputs


def nearest(a, b):
    """For each row of a, the distance to the nearest row of b."""
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(squared.clip(0).min(1))


def main():
    scores = load_scores()
    for level, (folder, group) in INPUTS.items():
        inputs = {city: link_inputs(folder, group, city) for split in REGION_SPLIT.values() for city in split}
        training = pd.concat([inputs[c] for c in REGION_SPLIT["train"]], ignore_index=True)
        columns = list(training.columns)
        assert all(list(x.columns) == columns for x in inputs.values()), "columns differ between cities"
        low, high = training.min(), training.max()
        _, mean, std = normalize(training.copy(), columns)
        scaled = {city: apply_normalize(x.copy(), columns, mean, std).to_numpy() for city, x in inputs.items()}

        print(f"\n{level} ({len(columns)} inputs)")
        print(f"{'city':22s} {'links':>5s} {'outside':>8s} {'distance':>9s} {'gap':>7s}")
        for split in ("train", "val", "test"):
            all_outside, all_distance = [], []
            for city in REGION_SPLIT[split]:
                x = inputs[city]
                outside = ((x > high) | (x < low)).any(axis=1).to_numpy()
                others = np.vstack([scaled[c] for c in REGION_SPLIT["train"] if c != city])
                distance = nearest(scaled[city], others)
                all_outside.append(outside)
                all_distance.append(distance)
                gap = ""
                if split in SUBSET:
                    level_score = score(scores[LEVELS[level]], SUBSET[split], only=city)
                    gap = f"{level_score - score(scores[BASELINE], SUBSET[split], only=city):+.3f}"
                print(f"{CITIES[city]:22s} {len(x):5d} {outside.mean():8.1%} {np.median(distance):9.2f} {gap:>7s}")
            outside, distance = np.concatenate(all_outside), np.concatenate(all_distance)
            gap = ""
            if split in SUBSET:
                level_score = score(scores[LEVELS[level]], SUBSET[split])
                gap = f"{level_score - score(scores[BASELINE], SUBSET[split]):+.3f}"
            print(
                f"{'all ' + split + ' cities':22s} {len(outside):5d} {outside.mean():8.1%} "
                f"{np.median(distance):9.2f} {gap:>7s}"
            )
        if level == "Level 1":
            for city in REGION_SPLIT["test"]:
                x = inputs[city]
                count = ((x > high) | (x < low)).sum()
                print(f"links outside per input, {CITIES[city]}: {count[count > 0].to_dict()}")
        print(f"inputs whose smallest training value is zero: {int((low == 0).sum())} of {len(columns)}")


if __name__ == "__main__":
    main()
