"""Checks of a level 3 build before any training run, and the Delft map (spec step 2, level 3).

Run from ~/thesis after level3.py train, with the L3 install:

    ~/thesis/envs/l3/bin/python -I bus-embeddings/thesis/features/level3_check.py --version res9_jev

The six checks (PASS / LOOK / FAIL each):
    1. Loss curve: training loss falls, and the best held-out loss is below the first epoch's.
    2. Held-out accuracy: on held-out training-city hexagons, neighbour pairs against far pairs, at
       least 0.60 (a coin flip is 0.50).
    3. Delft clusters: Delft's hexagons in 8 groups (k-means on the 64 numbers); no group holds half of
       them. Each group is described by the tags it has more of than Delft on average. Then the fallback
       rule: Delft's city hexagons in 4 groups, none over 75%, and the old centre closer together than the
       city in general (see check_delft_city).
    4. Spot checks: for a few known places, the 5 hexagons with the most similar numbers (cosine after
       subtracting the mean vector), with their most common tags. For the eye only (LOOK).
    5. No constant columns: every one of the 64 link columns varies over the links of the 18 cities.
    6. Val/test in range: per column, the share of val/test link values outside the training links'
       range is under 5%, and the val/test mean lies within one training standard deviation.

Writes data/corridor/level3/<version>/checks.txt and notes/maps/l3_<version>_delft.html (clusters,
the hexagons each corridor covers with their shares, the links).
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

sys.path.insert(0, str(Path(__file__).parent))  # -I leaves the script folder out
import level1  # noqa: E402
import level2  # noqa: E402
import level3  # noqa: E402
from corridors import TO_LONLAT  # noqa: E402

DELFT = "GM0503"
CLUSTERS = 8
DELFT_MARKT = (52.0116, 4.3593)  # (lat, lon), the middle of the old centre
OLD_CENTRE_M = 500
CITY_BUILDINGS_PER_KM2 = 190  # about 20 buildings in a res 9 hexagon
SPOTS = {  # (lat, lon) of places whose look-alikes are easy to judge
    "Delft station": (52.0067, 4.3565),
    "Delft Markt (old centre)": (52.0116, 4.3593),
    "TU Delft campus": (51.9990, 4.3730),
    "Rotterdam Centraal": (51.9244, 4.4690),
    "Rotterdam Waalhaven (port)": (51.8870, 4.4300),
    "Leiden centre": (52.1590, 4.4900),
}
NOTES_MAPS = level1.DATA.parent / "notes/maps"

LINES, VERDICTS = [], []  # what goes into checks.txt, and (number, name, verdict) per check


def say(text=""):
    print(text)
    LINES.append(text)


def verdict(number, name, ok, detail, look=False):
    result = "LOOK" if look else ("PASS" if ok else "FAIL")
    VERDICTS.append((number, name, result))
    say(f"[{result}] {number}. {name}: {detail}")


def read_vectors(path):
    """Ids (first column) and the numbers of the other columns of a vector file."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        ids, rows = [], []
        for r in reader:
            ids.append(r[0])
            rows.append([float(v) for v in r[1:]])
    return ids, np.array(rows)


def link_table(version, cities):
    ids, rows = [], []
    for city in cities:
        city_ids, city_rows = read_vectors(level1.DATA / f"corridor/features/{city}/level3_{version}.csv")
        ids += city_ids
        rows.append(city_rows)
    return ids, np.vstack(rows)


def top_tags(values, tags, n=3):
    """The n tags with the largest values."""
    return ", ".join(tags[j] for j in np.argsort(-values)[:n])


def check_training(version):
    """Checks 1 and 2, from the epoch rows that level3.py train wrote."""
    with open(level3.L3 / version / "epochs.csv", newline="") as f:
        epochs = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    say("epoch  train loss  held-out loss  held-out accuracy")
    for e in epochs:
        say(f"{int(e['epoch']):5d}  {e['train_loss']:10.4f}  {e['held_out_loss']:13.4f}  {e['held_out_accuracy']:17.3f}")
    first, last = epochs[0], epochs[-1]
    best = min(epochs, key=lambda e: e["held_out_loss"])
    verdict(1, "loss curve", last["train_loss"] < first["train_loss"] and best["held_out_loss"] < first["held_out_loss"],
            f"train {first['train_loss']:.4f} -> {last['train_loss']:.4f}; best held-out "
            f"{best['held_out_loss']:.4f} at epoch {int(best['epoch'])} (epoch 1: {first['held_out_loss']:.4f})")
    verdict(2, "held-out accuracy", best["held_out_accuracy"] >= 0.60,
            f"{best['held_out_accuracy']:.3f} at the best epoch (coin flip 0.500)")


def delft_rows(hex_ids):
    """Rows of the hexagons whose centre lies in Delft's OSM piece."""
    _, corridors, _ = level1.load_corridors(DELFT)
    x0, y0, x1, y1 = shapely.union_all(corridors).bounds
    margin = level3.OSM_MARGIN_M - level3.CORRIDOR_M
    piece = shapely.box(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    centres = [shapely.Point(h3.cell_to_latlng(c)[::-1]) for c in hex_ids]
    return np.flatnonzero(shapely.contains(piece, level1.to_metres(np.array(centres, dtype=object))))


def check_delft_groups(delft, hex_ids, vectors, inputs, tags):
    """Check 3: k-means groups of Delft's hexagons. Returns each hexagon's group and (group, size, tags) rows."""
    groups = KMeans(n_clusters=CLUSTERS, n_init=10, random_state=level3.SEED).fit(vectors[delft]).labels_
    sizes = np.bincount(groups, minlength=CLUSTERS)
    say(f"Delft: {len(delft)} hexagons with a centre in Delft's piece, in {CLUSTERS} groups")
    delft_mean = inputs[delft].mean(axis=0)
    descriptions = []
    for g in np.argsort(-sizes):
        more = top_tags(inputs[delft][groups == g].mean(axis=0) - delft_mean, tags)
        descriptions.append((int(g), int(sizes[g]), more))
        say(f"  group {g}: {sizes[g]:4d} hexagons; more than average: {more}")
    city_ok, city_detail = check_delft_city(delft, hex_ids, vectors, inputs, tags)
    verdict(3, "Delft clusters", sizes.max() < 0.5 * len(delft) and city_ok,
            f"largest group {sizes.max()} of {len(delft)} ({sizes.max() / len(delft):.0%}); {city_detail}; "
            f"judge the map too")
    return groups, descriptions


def check_delft_city(delft, hex_ids, vectors, inputs, tags):
    """Part of check 3: is Delft's city squashed into one blob? (the fallback rule decided on 2026-12-01)

    Most of Delft's piece is countryside, so the city gets only a few of the 8 colours even when its numbers
    still differ. This tests the city itself: its hexagons (urban traffic zone, 190+ buildings per km², the
    same bar as 20 in a res 9 hexagon) are split into 4 groups, none may hold over 75% of them, and the old
    centre (city hexagons within 500 m of the Markt) must sit closer together than city hexagons in general
    (mean distance under 0.8 times theirs). If this fails, Hex2vec learns only from hexagons within 3 rings
    of a training corridor instead.
    """
    counts = np.expm1(inputs)
    column = {t: j for j, t in enumerate(tags)}
    buildings = sum(counts[:, column[t]] for t in ("building=yes", "building=house", "building=apartments") if t in column)
    city = np.array([i for i in delft if counts[i, column["zone:traffic=NL:urban"]] > 0
                     and buildings[i] / h3.cell_area(hex_ids[i], unit="km^2") >= CITY_BUILDINGS_PER_KM2])
    if len(city) < 20:
        return False, f"only {len(city)} city hexagons found"
    groups = KMeans(n_clusters=4, n_init=10, random_state=level3.SEED).fit(vectors[city]).labels_
    sizes = np.bincount(groups, minlength=4)
    city_mean = inputs[city].mean(axis=0)
    say(f"Delft city: {len(city)} hexagons (urban zone, {CITY_BUILDINGS_PER_KM2}+ buildings per km2) in 4 groups")
    for g in np.argsort(-sizes):
        say(f"  city group {g}: {sizes[g]:4d} hexagons; more than city average: "
            f"{top_tags(inputs[city][groups == g].mean(axis=0) - city_mean, tags)}")

    centred = vectors[city] - vectors[city].mean(axis=0)
    old = np.array([h3.great_circle_distance(h3.cell_to_latlng(hex_ids[i]), DELFT_MARKT, unit="m") <= OLD_CENTRE_M
                    for i in city])
    if old.sum() < 2 or (~old).sum() < 2:
        return False, f"old centre has {old.sum()} city hexagons, too few to compare"

    def mean_distance(a, b):
        return float(np.linalg.norm(centred[a][:, None] - centred[b][None], axis=2).mean())

    within_old, within_rest = mean_distance(old, old), mean_distance(~old, ~old)
    say(f"  old centre ({old.sum()} hexagons within {OLD_CENTRE_M} m of the Markt): mean distance among them "
        f"{within_old:.2f}, to the rest of the city {mean_distance(old, ~old):.2f}, among the rest {within_rest:.2f}")
    ok = sizes.max() <= 0.75 * len(city) and within_old < 0.8 * within_rest
    return ok, (f"city: largest of 4 groups {sizes.max() / len(city):.0%}, old centre at "
                f"{within_old / within_rest:.2f} times the city's spread")


def spot_checks(res, hex_ids, hexes, vectors, inputs, tags):
    """Check 4: the look-alikes of a few known places."""
    # Centred first: all vectors share a large common direction, which makes plain cosine near 1 for any pair.
    centred = vectors - vectors.mean(axis=0)
    unit = centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-12)
    row_of = {c: i for i, c in enumerate(hex_ids)}
    say("spot checks: the 5 most similar hexagons (cosine after subtracting the mean vector) and their 3 most common tags")
    for name, (lat, lon) in SPOTS.items():
        cell = h3.latlng_to_cell(lat, lon, res)
        if cell not in row_of:
            say(f"  {name}: hexagon {cell} not in this build")
            continue
        i = row_of[cell]
        similarity = unit @ unit[i]
        similarity[i] = -np.inf
        say(f"  {name} ({hexes[i]['source']}; own tags: {top_tags(inputs[i], tags)})")
        for j in np.argsort(-similarity)[:5]:
            lat_j, lon_j = h3.cell_to_latlng(hex_ids[j])
            say(f"    {similarity[j]:.3f}  {hexes[j]['source']} ({lat_j:.4f}, {lon_j:.4f}): {top_tags(inputs[j], tags)}")
    verdict(4, "spot checks", True, "read the lists above", look=True)


def check_link_columns(version):
    """Checks 5 and 6, on the link columns of the 18 cities."""
    split = level3.region_split()
    train_ids, train_cols = link_table(version, split["train"])
    other_ids, other_cols = link_table(version, split["val"] + split["test"])
    spread = np.vstack([train_cols, other_cols]).std(axis=0)
    verdict(5, "no constant columns", bool((spread > 1e-6).all()),
            f"{len(train_ids) + len(other_ids)} links; smallest column spread {spread.min():.4g}, largest "
            f"{spread.max():.4g}; {int((spread < 0.01 * spread.max()).sum())} columns under 1% of the largest")
    low, high = train_cols.min(axis=0), train_cols.max(axis=0)
    outside = ((other_cols < low) | (other_cols > high)).mean(axis=0)
    shift = np.abs(other_cols.mean(axis=0) - train_cols.mean(axis=0)) / np.maximum(train_cols.std(axis=0), 1e-12)
    verdict(6, "val/test in range", bool(outside.max() < 0.05 and shift.max() < 1.0),
            f"{len(other_ids)} val/test links; most outside the training range: {outside.max():.1%} "
            f"(column {int(outside.argmax()) + 1}); largest mean shift {shift.max():.2f} training std "
            f"(column {int(shift.argmax()) + 1})")


def main(version):
    settings = json.loads((level3.L3 / version / "settings.json").read_text())
    res, tags_name = settings["res"], settings["tags"]
    with open(level2.L2 / f"3_kept/{tags_name}.csv", newline="") as f:
        tags = [r["tag"] for r in csv.DictReader(f)]
    hexes, counts = level3.load_table(res, tags)
    inputs = np.log1p(counts)  # what Hex2vec saw
    hex_ids, vectors = read_vectors(level3.L3 / version / "hexagon_vectors.csv")
    assert hex_ids == [r["h3"] for r in hexes], "hexagon_vectors.csv and hexagons.csv differ"

    say(f"level 3 checks, version {version} (res {res}, {len(tags)} {tags_name} tags)")
    say()
    check_training(version)
    say()
    delft = delft_rows(hex_ids)
    groups, descriptions = check_delft_groups(delft, hex_ids, vectors, inputs, tags)
    say()
    spot_checks(res, hex_ids, hexes, vectors, inputs, tags)
    say()
    check_link_columns(version)
    say()
    say("summary: " + ", ".join(f"{number} {result}" for number, _, result in VERDICTS))
    (level3.L3 / version / "checks.txt").write_text("\n".join(LINES) + "\n")

    write_map(version, res, hex_ids, delft, groups, descriptions, hexes)


def write_map(version, res, hex_ids, delft, groups, descriptions, hexes):
    """Delft: the k-means groups, the hexagons each corridor covers (with shares) and the links."""
    def ring(cell):  # corners as [lat, lon], rounded to about 1 m
        return [[round(lat, 5), round(lon, 5)] for lat, lon in h3.cell_to_boundary(cell)]

    # Short keys keep the page small: b = boundary, g = group (cells) or geometry (links).
    cells = [{"b": ring(hex_ids[i]), "g": int(g), "learn": hexes[i]["learn"] == "1"} for i, g in zip(delft, groups)]
    shares = {}
    with open(level3.res_folder(res) / f"links/{DELFT}.csv", newline="") as f:
        for r in csv.DictReader(f):
            shares.setdefault(r["id"], []).append([r["h3"], round(float(r["share"]), 3)])
    corridor_cells = sorted({cell for rows in shares.values() for cell, _ in rows})
    links = []
    for feat in json.loads((level1.DATA / f"corridor/geometry/{DELFT}/paths.geojson").read_text())["features"]:
        geom = shapely.geometry.shape(feat["geometry"])
        if geom.geom_type != "LineString":
            continue
        points = [TO_LONLAT(x, y) for x, y in geom.simplify(3).coords]  # 3 m simplification
        links.append({"id": feat["properties"]["id"], "g": [[round(lat, 5), round(lon, 5)] for lon, lat in points]})
    data = {"version": version, "cells": cells, "groups": descriptions, "links": links, "shares": shares,
            "corridor": {c: ring(c) for c in corridor_cells}}
    NOTES_MAPS.mkdir(exist_ok=True)
    path = NOTES_MAPS / f"l3_{version}_delft.html"
    path.write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {path}")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>L3 Delft hexagons</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{margin:0;height:100%;font:13px system-ui,sans-serif}#map{position:absolute;inset:0}
.box{background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);max-width:360px;line-height:1.45}
.box h1{font-size:15px;margin:0 0 6px}.sw{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:middle;border-radius:2px}</style>
</head><body><div id="map"></div><script>
const D=__DATA__;
const PAL=["#4e79a7","#f28e2b","#e15759","#76b7b2","#59a14f","#edc948","#b07aa1","#9c755f"];
const map=L.map("map",{preferCanvas:true}).setView([52.005,4.36],13);
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",{maxZoom:20,maxNativeZoom:16,attribution:"Tiles &copy; Esri"}).addTo(map);
const cv=L.canvas({padding:.3});
const desc={};D.groups.forEach(([g,n,t])=>desc[g]=[n,t]);
const groups=L.layerGroup();
D.cells.forEach(c=>L.polygon(c.b,{color:PAL[c.g],weight:.5,fillColor:PAL[c.g],fillOpacity:.45,renderer:cv})
  .bindPopup(`<b>group ${c.g}</b> (${desc[c.g][0]} hexagons)<br>more than average: ${desc[c.g][1]}<br>${c.learn?"learned from":"not learned from"}`).addTo(groups));
const cor=L.layerGroup();
Object.values(D.corridor).forEach(b=>L.polygon(b,{color:"#333",weight:1,fill:false,renderer:cv}).addTo(cor));
const hi=L.layerGroup().addTo(map);
const links=L.layerGroup();
D.links.forEach(l=>L.polyline(l.g,{color:"#111",weight:3,opacity:.85,renderer:cv}).on("click",e=>{
  hi.clearLayers();L.polyline(l.g,{color:"#d62728",weight:5}).addTo(hi);
  const rows=(D.shares[l.id]||[]).map(([c,s])=>{L.polygon(D.corridor[c],{color:"#d62728",weight:2,fillOpacity:.15+.6*s}).bindTooltip((100*s).toFixed(1)+"%",{permanent:true,direction:"center"}).addTo(hi);return `${(100*s).toFixed(1)}%`});
  L.popup().setLatLng(e.latlng).setContent(`<b>link ${l.id}</b><br>${rows.length} hexagons, shares: ${rows.join(", ")}`).openOn(map);
}).addTo(links));
groups.addTo(map);links.addTo(map);
L.control.layers(null,{"Groups (k-means on the 64 numbers)":groups,"Hexagons the corridors cover":cor,"Links (click one)":links},{collapsed:false}).addTo(map);
const ctl=L.control({position:"bottomleft"});
ctl.onAdd=()=>{const d=L.DomUtil.create("div","box");
  d.innerHTML=`<h1>L3 ${D.version}: Delft</h1>Each colour is a group of hexagons with similar Hex2vec numbers. Good: groups match real areas (old centre, housing, campus, industry, green, water).<br>Click a link to see the hexagons its corridor covers and the share of the corridor in each (the weights of its average).<div style="margin-top:6px">`+
  D.groups.map(([g,n,t])=>`<div><span class="sw" style="background:${PAL[g]}"></span><b>${g}</b> (${n}): ${t}</div>`).join("")+"</div>";
  L.DomEvent.disableClickPropagation(d);L.DomEvent.disableScrollPropagation(d);return d};
ctl.addTo(map);
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="res<8|9|10>_<jev|all>, e.g. res9_all")
    main(parser.parse_args().version)
