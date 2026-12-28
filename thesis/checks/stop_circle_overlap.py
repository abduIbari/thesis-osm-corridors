"""How much of each link's corridor lies inside the 500 m circles around its two stops?

Geometry only, no training. The circles are drawn as in the baseline (graph/osm_features.py): the stop's coordinates
from nodes_stop.csv, projected to EPSG:28992, with a buffer of 500 m. Prints the mean share of the corridor area inside
the two circles, and the share of links whose corridor lies fully inside (at least 99.99% of its area).

    bus-embeddings/.venv/bin/python -I bus-embeddings/thesis/checks/stop_circle_overlap.py   # from ~/thesis, seconds
"""

import csv
import json
import statistics
import sys
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import DATA, region_split  # noqa: E402

RADIUS_M = 500
TO_METRES = Transformer.from_crs(4326, 28992, always_xy=True).transform


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def shares(city):
    """Share of each corridor of a city that lies inside the circles around the link's two stops."""
    circle = {
        s["stop_id"]: Point(TO_METRES(float(s["lon"]), float(s["lat"]))).buffer(RADIUS_M)
        for s in read(DATA / "artifacts" / city / "nodes_stop.csv")
    }
    corridors = json.loads((DATA / "corridor/geometry" / city / "corridors.geojson").read_text())
    corridor = {f["properties"]["id"]: shape(f["geometry"]) for f in corridors["features"]}
    result = []
    for link in read(DATA / "artifacts" / city / "nodes_link.csv"):
        area = corridor[link["id"]]
        circles = unary_union([circle[link["src"]], circle[link["dst"]]])
        result.append(area.intersection(circles).area / area.area)
    return result


def main():
    split = region_split()
    groups = {name: [s for city in split[name] for s in shares(city)] for name in ("train", "val", "test")}
    groups = {"all": [s for g in groups.values() for s in g], **groups}
    print(f"{'cities':8s} {'links':>5s} {'mean share inside':>18s} {'links fully inside':>19s}")
    for name, values in groups.items():
        inside = sum(v >= 0.9999 for v in values) / len(values)
        print(f"{name:8s} {len(values):5d} {statistics.mean(values):18.1%} {inside:19.1%}")


if __name__ == "__main__":
    main()
