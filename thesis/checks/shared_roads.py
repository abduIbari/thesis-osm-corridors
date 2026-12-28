"""How many links of the unseen cities share their corridor with the training cities?

Geometry only, no training. For each link of a validation or test city: the share of its corridor area that lies inside
the union of all training corridors. A link counts as shared if that share is more than half.

    bus-embeddings/.venv/bin/python -I bus-embeddings/thesis/checks/shared_roads.py   # from ~/thesis, under a minute
"""

import json
import sys
from pathlib import Path

import shapely
from shapely.geometry import shape

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from city_table import CITIES  # noqa: E402
from common import DATA, region_split  # noqa: E402


def corridors(city):
    features = json.loads((DATA / "corridor/geometry" / city / "corridors.geojson").read_text())["features"]
    return [shape(f["geometry"]) for f in features]


def main():
    split = region_split()
    training = shapely.union_all([c for city in split["train"] for c in corridors(city)])
    for name in ("val", "test"):
        print(f"\n{name + ' city':18s} {'links':>5s} {'more than half':>15s} {'up to half':>11s} {'nothing shared':>15s}")
        total = [0, 0, 0, 0]
        for city in split[name]:
            share = [c.intersection(training).area / c.area for c in corridors(city)]
            row = [len(share), sum(s > 0.5 for s in share), sum(0 < s <= 0.5 for s in share), sum(s == 0 for s in share)]
            total = [a + b for a, b in zip(total, row)]
            print(f"{CITIES[city]:18s} {row[0]:5d} {row[1]:15d} {row[2]:11d} {row[3]:15d}")
        print(f"{'all':18s} {total[0]:5d} {total[1]:15d} {total[2]:11d} {total[3]:15d}")


if __name__ == "__main__":
    main()
