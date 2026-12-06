"""Level 3 look: every hexagon of all 18 cities, coloured by its Hex2vec group.

The groups come from k-means on the 64 Hex2vec numbers, fitted on the learning hexagons only and then
applied to every hexagon (so val/test hexagons get a group without shaping the groups). Each group is
described by the tags it has more of than the average hexagon. The page also shows each city's OSM box,
its links (click one to see the hexagons its corridor covers and the share of the corridor in each) and
whether a hexagon was learned from, held out for the quiz, or only used (a val/test or edge hexagon).

Run from ~/thesis with the L3 install, after level3.py train:

    ~/thesis/envs/l3/bin/python -I bus-embeddings/thesis/pages/l3_groups_map.py --version res9_jev

Writes notes/maps/l3_<version>_all_cities.html.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import h3
import numpy as np
import shapely
from sklearn.cluster import KMeans

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "features"))  # -I leaves the script folders out
sys.path.insert(0, str(HERE.parent))  # thesis/common.py
sys.path.insert(0, str(HERE))
import level1  # noqa: E402
import level2  # noqa: E402
import level3  # noqa: E402
from corridors import TO_LONLAT  # noqa: E402
from hex_options_map import NAMES  # noqa: E402

GROUPS = 8  # the same number as the Delft check
NOTES_MAPS = level1.DATA.parent / "notes/maps"


def read_vectors(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        ids, rows = [], []
        for r in reader:
            ids.append(r[0])
            rows.append([float(v) for v in r[1:]])
    return ids, np.array(rows)


def lonlat_box(corridors):
    """A city's OSM box (corridor extent + 100 m = path extent + 200 m) as [[south, west], [north, east]]."""
    x0, y0, x1, y1 = shapely.union_all(corridors).bounds
    margin = level3.OSM_MARGIN_M - level3.CORRIDOR_M
    corners = [TO_LONLAT(x, y) for x in (x0 - margin, x1 + margin) for y in (y0 - margin, y1 + margin)]
    lons, lats = zip(*corners)
    return [[round(min(lats), 5), round(min(lons), 5)], [round(max(lats), 5), round(max(lons), 5)]]


def main(version):
    settings = json.loads((level3.L3 / version / "settings.json").read_text())
    res, tags_name = settings["res"], settings["tags"]
    with open(level2.L2 / f"3_kept/{tags_name}.csv", newline="") as f:
        tags = [r["tag"] for r in csv.DictReader(f)]
    hexes, counts = level3.load_table(res, tags)
    inputs = np.log1p(counts)
    hex_ids, vectors = read_vectors(level3.L3 / version / "hexagon_vectors.csv")
    assert hex_ids == [r["h3"] for r in hexes], "hexagon_vectors.csv and hexagons.csv differ"
    index = {c: i for i, c in enumerate(hex_ids)}

    learn = np.array([r["learn"] == "1" for r in hexes])
    kmeans = KMeans(n_clusters=GROUPS, n_init=10, random_state=level3.SEED).fit(vectors[learn])
    groups = kmeans.predict(vectors)
    overall = inputs.mean(axis=0)
    descriptions = []
    for g in range(GROUPS):
        members = groups == g
        more = inputs[members].mean(axis=0) - overall
        descriptions.append([g, int(members.sum()), ", ".join(tags[j] for j in np.argsort(-more)[:3])])

    def role(r):  # 0 learned from, 1 held out for the quiz, 2 only used (val/test or edge hexagon)
        return 0 if r["learn"] == "1" and r["held_out"] == "0" else 1 if r["learn"] == "1" else 2

    cells = [[[[round(a, 5), round(b, 5)] for a, b in h3.cell_to_boundary(r["h3"])], int(g), role(r)]
             for r, g in zip(hexes, groups)]

    split = level3.region_split()
    part_of = {city: part for part, cities in split.items() for city in cities}
    cities, links, shares = [], [], {}
    for city in sorted(part_of):
        _, corridors, _ = level1.load_corridors(city)
        cities.append({"gm": city, "name": NAMES[city], "part": part_of[city], "box": lonlat_box(corridors)})
        with open(level3.res_folder(res) / f"links/{city}.csv", newline="") as f:
            for r in csv.DictReader(f):
                shares.setdefault(r["id"], []).append([index[r["h3"]], round(float(r["share"]), 3)])
        paths = json.loads((level1.DATA / f"corridor/geometry/{city}/paths.geojson").read_text())["features"]
        for feat in paths:
            geom = shapely.geometry.shape(feat["geometry"])
            if geom.geom_type != "LineString":  # 3 zero-length links are points
                continue
            points = [TO_LONLAT(x, y) for x, y in geom.simplify(3).coords]
            links.append({"id": feat["properties"]["id"], "c": city,
                          "g": [[round(lat, 5), round(lon, 5)] for lon, lat in points]})

    data = {"version": version, "res": res, "tags": tags_name, "cells": cells, "groups": descriptions,
            "cities": cities, "links": links, "shares": shares}
    NOTES_MAPS.mkdir(exist_ok=True)
    path = NOTES_MAPS / f"l3_{version}_all_cities.html"
    template = (HERE / "l3_groups_map.html").read_text()
    path.write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB): {len(cells)} hexagons, {len(links)} links")
    for g, n, t in descriptions:
        print(f"  group {g}: {n:6d} hexagons; more than average: {t}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="res9_jev", help="res<8|9|10>_<jev|all>, e.g. res9_all")
    main(parser.parse_args().version)
