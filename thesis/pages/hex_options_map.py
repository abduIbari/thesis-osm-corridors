"""Level 3 look: all 18 cities on one map, with the Hex2vec learning-set options.

Draws each city's OSM piece (box), its links and stops, the H3 res-9 hexagons the
corridors touch, and for each learning-set option which hexagons Hex2vec would
learn from (green) and which are left out (red). One option is shown at a time.

Options (all keep only hexagons fully inside a training city's OSM piece, so no
hexagon with missing OSM data is learned from):
    A        training pieces, minus every hexagon a val/test corridor touches
    A_ring   A, minus also the ring of hexagons around those
    A_strict training pieces, minus every hexagon touching a val/test piece
    B        only hexagons a training corridor touches, minus those a val/test corridor touches

Needs h3, shapely and pyproj (not in thesis/.venv). Run from ~/thesis:

    <python with h3> -I bus-embeddings-l3/thesis/pages/hex_options_map.py notes/maps/all_cities_hexagons.html
"""

import ast
import csv
import json
import sys
from pathlib import Path

import h3
from pyproj import Transformer
from shapely import union_all
from shapely.geometry import Polygon, box, shape

DATA = Path("/home/abdulbari/thesis/data")
CONFIG = Path(__file__).parents[2] / "src/bus_embeddings/training/config.py"
RES = 9
PIECE_MARGIN_M = 200  # corridors.py cut: path extent + 200 m
CORRIDOR_M = 100
TO_LL = Transformer.from_crs(28992, 4326, always_xy=True).transform
TO_RD = Transformer.from_crs(4326, 28992, always_xy=True).transform
NAMES = {"GM0281": "Tiel", "GM0503": "Delft", "GM0546": "Leiden", "GM0590": "Papendrecht", "GM0599": "Rotterdam",
         "GM0629": "Wassenaar", "GM1681": "Borger-Odoorn", "GM1950": "Westerwolde", "GM0047": "Veendam",
         "GM0059": "Achtkarspelen", "GM0518": "Den Haag", "GM1731": "Midden-Drenthe", "GM1842": "Midden-Delfland",
         "GM0312": "Bunnik", "GM0344": "Utrecht", "GM1690": "De Wolden", "GM1930": "Nissewaard",
         "GM1969": "Westerkwartier"}


def region_split():
    for node in ast.parse(CONFIG.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "REGION_SPLIT":
            return ast.literal_eval(node.value)
    raise KeyError("REGION_SPLIT")


def hex_rd(cell):
    return Polygon([TO_RD(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])


def cells_in(poly_rd, buffer=0):
    """Cells whose centre lies in the polygon (optionally buffered first)."""
    p = poly_rd.buffer(buffer) if buffer else poly_rd
    out = set()
    for q in [p] if p.geom_type == "Polygon" else p.geoms:
        ring = [TO_LL(x, y)[::-1] for x, y in q.exterior.coords]
        holes = [[TO_LL(x, y)[::-1] for x, y in h.coords] for h in q.interiors]
        out |= set(h3.polygon_to_cells(h3.LatLngPoly(ring, *holes), RES))
    return out


def touched(poly_rd):
    """Cells that intersect the polygon at all (a res-9 cell is under 200 m from centre to corner)."""
    return {c for c in cells_in(poly_rd, 200) if hex_rd(c).intersects(poly_rd)}


def cell_ll(cell):
    return [[round(a, 5), round(b, 5)] for a, b in h3.cell_to_boundary(cell)]


def main(out_path):
    split = region_split()
    part_of = {gm: part for part, cities in split.items() for gm in cities}
    train, other = split["train"], split["val"] + split["test"]

    corridors, pieces = {}, {}
    for gm in part_of:
        feats = json.load(open(DATA / f"corridor/geometry/{gm}/corridors.geojson"))["features"]
        corridors[gm] = union_all([shape(f["geometry"]) for f in feats])
        x0, y0, x1, y1 = corridors[gm].bounds
        m = PIECE_MARGIN_M - CORRIDOR_M  # corridor extent is path extent + 100 m
        pieces[gm] = box(x0 - m, y0 - m, x1 + m, y1 + m)

    touched_by = {gm: touched(corridors[gm]) for gm in part_of}
    train_touch = set().union(*(touched_by[g] for g in train))
    other_touch = set().union(*(touched_by[g] for g in other))
    ring = set().union(*(set(h3.grid_disk(c, 1)) for c in other_touch)) - other_touch
    other_pieces = union_all([pieces[g] for g in other])

    in_train_piece = set().union(*(cells_in(pieces[g]) for g in train))
    fully_inside = {c for c in in_train_piece | train_touch if any(hex_rd(c).within(pieces[g]) for g in train)}
    touches_other_piece = {c for c in fully_inside if hex_rd(c).intersects(other_pieces)}

    options = {
        "A": {c: c not in other_touch for c in fully_inside},
        "A_ring": {c: c not in other_touch and c not in ring for c in fully_inside},
        "A_strict": {c: c not in touches_other_piece for c in fully_inside},
        "B": {c: c in fully_inside and c not in other_touch for c in train_touch},
    }
    stats = {k: {"learn": sum(v.values()), "left_out": len(v) - sum(v.values())} for k, v in options.items()}
    delft = touched_by["GM0503"]
    for k, v in options.items():
        stats[k]["delft_corridor_kept"] = sum(1 for c in delft if v.get(c))
    stats["delft_corridor_total"] = len(delft)
    stats["shared_train_and_valtest"] = len(train_touch & other_touch)
    stats["corridor_cells"] = len(set().union(*touched_by.values()))
    print(json.dumps(stats, indent=1))

    cells = sorted(set().union(*(set(v) for v in options.values())))
    index = {c: i for i, c in enumerate(cells)}
    corridor_cells = {}
    for gm, cs in touched_by.items():
        for c in cs:
            corridor_cells.setdefault(c, []).append(gm)

    cities, links, stops = [], [], []
    for gm, part in part_of.items():
        x0, y0, x1, y1 = pieces[gm].bounds
        lons, lats = zip(*[TO_LL(x, y) for x in (x0, x1) for y in (y0, y1)])
        cities.append({"gm": gm, "name": NAMES[gm], "part": part,
                       "box": [[round(min(lats), 5), round(min(lons), 5)], [round(max(lats), 5), round(max(lons), 5)]]})
        for f in json.load(open(DATA / f"corridor/geometry/{gm}/paths.geojson"))["features"]:
            geom = shape(f["geometry"])
            if geom.geom_type == "LineString":  # 3 zero-length links are points
                pts = [TO_LL(x, y) for x, y in geom.simplify(3).coords]
                links.append({"id": f["properties"]["id"], "c": gm, "g": [[round(la, 5), round(lo, 5)] for lo, la in pts]})
        with open(DATA / f"artifacts/{gm}/nodes_stop.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                stops.append([round(float(row["lat"]), 5), round(float(row["lon"]), 5), row["stop_id"], gm])

    data = {
        "cities": cities, "links": links, "stops": stops,
        "cells": [cell_ll(c) for c in cells],
        "opt": {k: [[index[c], int(v)] for c, v in d.items()] for k, d in options.items()},
        "corridor": [{"b": cell_ll(c), "c": sorted(v)} for c, v in sorted(corridor_cells.items())],
        "stats": stats,
    }
    template = (Path(__file__).parent / "hex_options_map.html").read_text()
    Path(out_path).write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {out_path}: {len(links)} links, {len(stops)} stops, {len(cells)} option cells")


if __name__ == "__main__":
    main(sys.argv[1])
