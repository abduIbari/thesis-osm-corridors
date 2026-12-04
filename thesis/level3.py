"""Spec step 2, level 3: Hex2vec vectors of H3 hexagons, averaged over each link's corridor.

Three steps, run one after another from ~/thesis with the L3 install (SRAI, CPU torch):

    PY=~/thesis/envs/l3/bin/python
    T=bus-embeddings-l3/thesis
    $PY -I $T/level3.py hexagons --res 9              # which hexagons, and how much of each corridor lies in each
    $PY -I $T/level3.py count --res 9                 # OSM tag counts per hexagon
    $PY -I $T/level3.py train --res 9 --tags jev      # Hex2vec, hexagon vectors, link columns

1. hexagons. Each city's OSM piece is the box around its corridors (path extent + 200 m, as in
   corridors.py cut). Hex2vec learns from the hexagons fully inside a training city's box, minus every
   hexagon a val or test corridor touches and the ring of neighbours around those (decided 2026-12-01,
   "A + ring"). A hexagon cut by a box edge has incomplete OSM, so it is never learned from. About 10% of
   the learning hexagons are held out: Hex2vec never trains on them, and their loss decides when training
   stops. They are held out in whole blocks (the parent cell two levels up, res 7 for res 9), so a
   held-out hexagon has held-out neighbours to be tested on. Writes data/corridor/level3/res<R>/
   hexagons.csv (every hexagon that is learned from or that a corridor touches, with the city piece its
   tags are counted from) and links/<GM>.csv (link id, hexagon, share of the link's corridor area in it).

2. count. Every tagged object counts once in every hexagon it lies in or touches, as in the Hex2vec paper
   and SRAI. Objects are read with level2.read_objects, so level 2's rules hold (no municipality borders,
   no relations that aren't areas). Only the 2,116 level 2 candidate tags are counted (3_kept/all.csv;
   the jev list is a subset of it). A hexagon is counted from a piece it lies fully inside when there is
   one, else from its own city's piece (an edge hexagon: its counts are incomplete). Writes
   res<R>/counts.csv (hexagon, tag, count; non-zero rows only).

3. train. Counts of the chosen tag list (3_kept/<tags>.csv) get log1p, no z-score (decided 2026-12-01:
   SRAI's Hex2vec has no normalisation layer, and z-score would make rare tags very loud). Empty
   hexagons are left out of learning, as in the paper. SRAI's Hex2VecModel and NeighbourDataset are used
   directly, because its Hex2VecEmbedder wrapper takes no held-out data and so can't stop early. A pair
   of neighbouring hexagons should score high, a hexagon and a random one at least 3 steps away low.
   Layers tags -> 150 -> 75 -> 64, Adam with learning rate 0.001, batch 32, at most 20 epochs, stop after
   3 epochs without a better held-out loss and keep the best epoch, seed 42. Then every hexagon gets its
   64 numbers, and every link the average over the hexagons its corridor covers, weighted by the share of
   the corridor in each. Writes res<R>_<tags>/ (model.pt, settings.json, tags.csv, epochs.csv,
   hexagon_vectors.csv, train.log) under data/corridor/level3/, and
   data/corridor/features/<GM>/level3_res<R>_<tags>.csv (id, corridor_l3_01 .. corridor_l3_64).
"""

import argparse
import ast
import csv
import datetime
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h3
import numpy as np
import shapely
from shapely import STRtree, box

sys.path.insert(0, str(Path(__file__).parent))  # -I leaves the script folder out
import level1  # noqa: E402  (data folder, corridors, metres)
import level2  # noqa: E402  (OSM reader, training cities, kept tag lists)
from corridors import CORRIDOR_M, OSM_MARGIN_M, TO_LONLAT  # noqa: E402

DATA = level1.DATA
L3 = DATA / "corridor/level3"
CONFIG = Path(__file__).parents[1] / "src/bus_embeddings/training/config.py"
HELD_OUT_SHARE = 0.10  # share of the learning hexagons' parent blocks held out for early stopping
LAYERS = [150, 75, 64]  # after the input layer (one input per tag); the last is the number of columns
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 3  # epochs without a better held-out loss before training stops
NEGATIVE_K = 2  # negatives are at least NEGATIVE_K + 1 steps away (the paper's and SRAI's default)
SEED = 42
THREADS = 4  # fixed, so reruns on the CPU add numbers in the same order


def region_split():
    """Horn's REGION_SPLIT (train, val, test city lists), read without importing his package."""
    for node in ast.parse(CONFIG.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "REGION_SPLIT":
            return ast.literal_eval(node.value)
    raise KeyError("REGION_SPLIT")


def res_folder(res):
    return L3 / f"res{res}"


def hexagons_in_metres(cells):
    """The hexagons as polygons in metres (EPSG:28992)."""
    lonlat = [shapely.Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)]) for c in cells]
    return level1.to_metres(np.array(lonlat, dtype=object))


def cells_near(geom, res):
    """Every hexagon that could touch `geom` (metres): centres within two edge lengths of it."""
    grown = shapely.buffer(geom, 2 * h3.average_hexagon_edge_length(res, unit="m"))
    cells = set()
    for part in getattr(grown, "geoms", [grown]):
        outer = [TO_LONLAT(x, y)[::-1] for x, y in part.exterior.coords]
        holes = [[TO_LONLAT(x, y)[::-1] for x, y in ring.coords] for ring in part.interiors]
        cells |= set(h3.polygon_to_cells(h3.LatLngPoly(outer, *holes), res))
    return sorted(cells)


# --- step 1: hexagons ---------------------------------------------------------------------------------


def city_hexagons(city, res):
    """A city's OSM piece (box in metres) and (link id, hexagon, share of the corridor) rows."""
    ids, corridors, _ = level1.load_corridors(city)
    x0, y0, x1, y1 = shapely.union_all(corridors).bounds  # path extent + CORRIDOR_M
    margin = OSM_MARGIN_M - CORRIDOR_M
    piece = box(x0 - margin, y0 - margin, x1 + margin, y1 + margin)

    cells = cells_near(shapely.union_all(corridors), res)
    polygons = hexagons_in_metres(cells)
    link_idx, cell_idx = STRtree(polygons).query(corridors, predicate="intersects")
    overlap = shapely.area(shapely.intersection(corridors[link_idx], polygons[cell_idx]))
    shares = overlap / shapely.area(corridors[link_idx])
    rows = [(ids[i], cells[j], share) for i, j, share in zip(link_idx, cell_idx, shares) if share > 0]

    missing = set(ids) - {link_id for link_id, _, _ in rows}
    assert not missing, f"{city}: links without any hexagon: {sorted(missing)[:5]}"
    covered = Counter()
    for link_id, _, share in rows:
        covered[link_id] += share
    assert min(covered.values()) > 0.999 and max(covered.values()) < 1.001, f"{city}: shares don't add up to 1"
    return piece, rows


def pieces_holding(cells, pieces):
    """For each hexagon, the cities whose piece holds it fully."""
    cities = sorted(pieces)
    tree = STRtree([pieces[c] for c in cities])
    cell_idx, piece_idx = tree.query(hexagons_in_metres(cells), predicate="within")
    holding = defaultdict(list)
    for i, j in zip(cell_idx, piece_idx):
        holding[cells[i]].append(cities[j])
    return holding


def hold_out(learn, res):
    """About HELD_OUT_SHARE of the learning hexagons, in whole parent blocks (res - 2)."""
    blocks = sorted({h3.cell_to_parent(c, res - 2) for c in learn})
    held_blocks = set(random.Random(SEED).sample(blocks, round(HELD_OUT_SHARE * len(blocks))))
    held_out = {c for c in learn if h3.cell_to_parent(c, res - 2) in held_blocks}
    return held_out, len(held_blocks), len(blocks)


def count_source(cell, corridor_cities, holding, train):
    """The city piece a hexagon's tags are counted from.

    First choice: the piece of a city whose corridor touches it, if that piece holds it fully. Then a
    training piece that holds it fully, then any piece that does. Last, its own city's piece, whose
    counts for it are incomplete (an edge hexagon).
    """
    full = holding[cell]
    choices = ([p for p in corridor_cities if p in full] or [p for p in full if p in train]
               or full or corridor_cities)
    return choices[0]


def hexagons(res):
    split = region_split()
    train, others = split["train"], split["val"] + split["test"]
    assert sorted(train) == sorted(level2.TRAINING_CITIES), "REGION_SPLIT and level2.TRAINING_CITIES differ"

    pieces, link_rows, touched = {}, {}, {}  # touched: city -> hexagons its corridors touch
    for city in sorted(train + others):
        pieces[city], link_rows[city] = city_hexagons(city, res)
        touched[city] = {cell for _, cell, _ in link_rows[city]}
    corridor_cells = set().union(*touched.values())
    corridor_cities = defaultdict(list)  # hexagon -> cities whose corridors touch it
    for city in sorted(touched):
        for cell in touched[city]:
            corridor_cities[cell].append(city)

    # Candidates: every corridor hexagon and every hexagon near a training piece.
    candidates = set(corridor_cells)
    for city in train:
        candidates |= set(cells_near(pieces[city], res))
    candidates = sorted(candidates)
    holding = pieces_holding(candidates, pieces)

    # The learning set, option A + ring: fully inside a training piece, away from val/test corridors.
    other_touch = set().union(*(touched[c] for c in others))
    ring = set().union(*(set(h3.grid_disk(c, 1)) for c in other_touch)) - other_touch
    learn = {c for c in candidates if any(p in train for p in holding[c])} - other_touch - ring
    held_out, held_blocks, blocks = hold_out(learn, res)

    needed = sorted(learn | corridor_cells)
    out = res_folder(res)
    (out / "links").mkdir(parents=True, exist_ok=True)
    with open(out / "hexagons.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["h3", "source", "learn", "held_out", "fully_inside", "corridor_of"])
        for c in needed:
            source = count_source(c, corridor_cities[c], holding, train)
            writer.writerow([c, source, int(c in learn), int(c in held_out), int(bool(holding[c])),
                             " ".join(corridor_cities[c])])
    for city, rows in link_rows.items():
        with open(out / f"links/{city}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "h3", "share"])
            writer.writerows((link_id, cell, repr(float(share))) for link_id, cell, share in rows)

    in_no_piece = {c for c in corridor_cells if not holding[c]}
    outside_own = {c for c in corridor_cells if not any(p in corridor_cities[c] for p in holding[c])}
    shared = set().union(*(touched[c] for c in train)) & other_touch
    print(f"res {res}: wrote {out}/hexagons.csv ({len(needed)} hexagons) and links/<GM>.csv for {len(link_rows)} cities")
    print(f"  corridor hexagons: {len(corridor_cells)}; touched by training and val/test corridors: {len(shared)}")
    print(f"  learning set: {len(learn)} ({len(learn) - len(held_out)} train, {len(held_out)} held out in "
          f"{held_blocks} of {blocks} res-{res - 2} blocks); left out for val/test: "
          f"{len(other_touch)} corridor hexagons + {len(ring)} ring")
    print(f"  corridor hexagons not fully inside their own piece: {len(outside_own)}; inside no piece at all "
          f"(counts incomplete): {len(in_no_piece)}")


# --- step 2: count ------------------------------------------------------------------------------------


def count(res):
    out = res_folder(res)
    cells_of = defaultdict(list)  # city piece -> hexagons counted from it
    with open(out / "hexagons.csv", newline="") as f:
        for r in csv.DictReader(f):
            cells_of[r["source"]].append(r["h3"])
    with open(level2.L2 / "3_kept/all.csv", newline="") as f:
        candidates = {r["tag"] for r in csv.DictReader(f)}

    counts = defaultdict(Counter)  # hexagon -> tag -> objects
    for city in sorted(cells_of):
        cells = cells_of[city]
        tree = STRtree(hexagons_in_metres(cells))
        stats = Counter()
        for part in level2.read_objects(city, stats):
            obj_idx, cell_idx = tree.query(level2.shapes_in_metres(part), predicate="intersects")
            kept = [[t for t in (f"{k}={v}" for k, v in tags.items()) if t in candidates] for _, _, tags, _ in part]
            for obj, cell in zip(obj_idx, cell_idx):
                counts[cells[cell]].update(kept[obj])
        print(f"{city}: {len(cells)} hexagons counted from this piece")
        level2.report(city, stats)

    rows = 0
    with open(out / "counts.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["h3", "tag", "count"])
        for cell in sorted(counts):
            for tag, n in sorted(counts[cell].items()):
                writer.writerow([cell, tag, n])
                rows += 1
    total = sum(len(v) for v in cells_of.values())
    print(f"wrote {out}/counts.csv: {rows} rows; {len(counts)} of {total} hexagons have at least one candidate tag")


# --- step 3: train ------------------------------------------------------------------------------------


def load_table(res, tags):
    """Hexagon rows (hexagons.csv) and their (hexagons x tags) counts for the chosen tag list."""
    out = res_folder(res)
    with open(out / "hexagons.csv", newline="") as f:
        hexes = list(csv.DictReader(f))
    row = {r["h3"]: i for i, r in enumerate(hexes)}
    col = {t: j for j, t in enumerate(tags)}
    table = np.zeros((len(hexes), len(tags)), dtype=np.float32)
    with open(out / "counts.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["tag"] in col:
                table[row[r["h3"]], col[r["tag"]]] = int(r["count"])
    return hexes, table


def fit_hex2vec(inputs, hexagon_ids, train_rows, held_rows, say):
    """Train Hex2vec on train_rows, stop early on held_rows. Returns the model (best epoch) and epoch rows."""
    import pandas as pd
    import pytorch_lightning as pl
    import torch
    from srai.embedders.hex2vec.model import Hex2VecModel
    from srai.embedders.hex2vec.neighbour_dataset import NeighbourDataset
    from srai.neighbourhoods import H3Neighbourhood
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    pl.seed_everything(SEED, workers=True)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)

    def pairs(rows):
        frame = pd.DataFrame(inputs[rows], index=hexagon_ids[rows])
        dataset = NeighbourDataset(frame, H3Neighbourhood(frame), NEGATIVE_K)
        # SRAI lists the neighbour pairs in the order of Python sets of hexagon ids, which changes with
        # every new process (string hashing is randomised). Sort the pairs, so the same seed gives the
        # same batches and reruns give the same numbers (found 2026-12-01: two runs differed from epoch 1).
        order = np.lexsort((dataset._positive_df_locs_lookup, dataset._anchor_df_locs_lookup))
        dataset._anchor_df_locs_lookup = dataset._anchor_df_locs_lookup[order]
        dataset._positive_df_locs_lookup = dataset._positive_df_locs_lookup[order]
        return dataset

    train_pairs = pairs(train_rows)
    held_pairs = pairs(held_rows)
    # The held-out triplets (anchor, neighbour, far hexagon) are drawn once, so every epoch is scored
    # on the same ones.
    triplets = [held_pairs[i] for i in range(len(held_pairs))]
    held_fixed = TensorDataset(*(torch.stack(part) for part in zip(*triplets)))
    say(f"pairs of neighbours: {len(train_pairs)} train, {len(held_fixed)} held out")

    class Hex2Vec(Hex2VecModel):
        """SRAI's model, scored on the held-out triplets: loss and share of pairs on the right side."""

        def validation_step(self, batch, batch_idx):
            anchor, positive, negative = batch
            scores = torch.cat([self.predict_scores(anchor, positive), self.predict_scores(anchor, negative)])
            target = torch.cat([torch.ones(len(anchor)), torch.zeros(len(anchor))])
            self.log("held_out_loss", F.binary_cross_entropy_with_logits(scores, target), on_epoch=True)
            self.log("held_out_accuracy", ((scores > 0).float() == target).float().mean(), on_epoch=True)

    class Keep(pl.Callback):
        """Writes one row per epoch and keeps the weights of the best held-out epoch."""

        def __init__(self):
            self.rows, self.best, self.best_state = [], float("inf"), None

        def on_train_epoch_end(self, trainer, module):  # after this epoch's held-out scoring and train loss
            metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
            row = {"epoch": trainer.current_epoch + 1, "train_loss": metrics.get("train_loss_epoch", float("nan")),
                   "held_out_loss": metrics["held_out_loss"], "held_out_accuracy": metrics["held_out_accuracy"]}
            self.rows.append(row)
            say(f"  epoch {row['epoch']}: train loss {row['train_loss']:.4f}, held-out loss "
                f"{row['held_out_loss']:.4f}, held-out accuracy {row['held_out_accuracy']:.3f}")
            if row["held_out_loss"] < self.best:
                self.best = row["held_out_loss"]
                self.best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}

    model = Hex2Vec(layer_sizes=[inputs.shape[1], *LAYERS], learning_rate=LEARNING_RATE)
    keep = Keep()
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS, accelerator="cpu", deterministic=True, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, num_sanity_val_steps=0,
        callbacks=[keep, pl.callbacks.EarlyStopping("held_out_loss", patience=PATIENCE, mode="min")],
    )
    started = datetime.datetime.now()
    trainer.fit(model, DataLoader(train_pairs, batch_size=BATCH_SIZE, shuffle=True),
                DataLoader(held_fixed, batch_size=1024))
    minutes = (datetime.datetime.now() - started).total_seconds() / 60
    best = min(keep.rows, key=lambda r: r["held_out_loss"])
    model.load_state_dict(keep.best_state)
    model.eval()
    say(f"trained {len(keep.rows)} epochs in {minutes:.1f} min; best epoch {best['epoch']} "
        f"(held-out loss {best['held_out_loss']:.4f}, accuracy {best['held_out_accuracy']:.3f})")
    return model, keep.best_state, keep.rows, best


def write_link_columns(res, version, hexagon_ids, vectors, names):
    """Each link: the average of its corridor's hexagon vectors, weighted by the share of the corridor in each."""
    vector_of = dict(zip(hexagon_ids, vectors))
    cities = sorted(p.stem for p in (res_folder(res) / "links").glob("*.csv"))
    for city in cities:
        sums, weights = defaultdict(lambda: np.zeros(len(names))), Counter()
        with open(res_folder(res) / f"links/{city}.csv", newline="") as f:
            for r in csv.DictReader(f):
                share = float(r["share"])
                sums[r["id"]] += share * vector_of[r["h3"]]
                weights[r["id"]] += share
        link_ids, _, _ = level1.load_corridors(city)
        assert set(link_ids) == set(sums), f"{city}: links and hexagon shares don't match"
        folder = DATA / f"corridor/features/{city}"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"level3_{version}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", *names])
            for link_id in link_ids:
                writer.writerow([link_id, *(repr(float(v)) for v in sums[link_id] / weights[link_id])])
    return len(cities)


def train(res, tags_name):
    import pytorch_lightning as pl
    import srai
    import torch

    version = f"res{res}_{tags_name}"
    fit = L3 / version
    fit.mkdir(parents=True, exist_ok=True)
    lines = [f"level3.py train --res {res} --tags {tags_name}, {datetime.datetime.now():%Y-%m-%d %H:%M}"]

    def say(text):
        print(text, flush=True)
        lines.append(text)

    with open(level2.L2 / f"3_kept/{tags_name}.csv", newline="") as f:
        tags = [r["tag"] for r in csv.DictReader(f)]
    hexes, counts = load_table(res, tags)
    inputs = np.log1p(counts)
    hexagon_ids = np.array([r["h3"] for r in hexes])
    learn = np.array([r["learn"] == "1" for r in hexes])
    held = np.array([r["held_out"] == "1" for r in hexes])
    empty = counts.sum(axis=1) == 0
    train_rows = learn & ~held & ~empty
    held_rows = learn & held & ~empty
    say(f"{len(tags)} tags ({tags_name}); {learn.sum()} learning hexagons, {(learn & empty).sum()} of them empty "
        f"(left out); {train_rows.sum()} train, {held_rows.sum()} held out")

    model, best_state, epochs, best = fit_hex2vec(inputs, hexagon_ids, train_rows, held_rows, say)
    with torch.no_grad():
        vectors = model(torch.from_numpy(inputs)).numpy().astype(np.float64)
    names = [f"corridor_l3_{i:02d}" for i in range(1, LAYERS[-1] + 1)]

    torch.save(best_state, fit / "model.pt")
    (fit / "settings.json").write_text(json.dumps({
        "res": res, "tags": tags_name, "tag_count": len(tags), "input": "log1p(count)", "layers": [len(tags), *LAYERS],
        "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "negative_k": NEGATIVE_K, "seed": SEED, "threads": THREADS, "held_out_share": HELD_OUT_SHARE,
        "epochs_run": len(epochs), "best_epoch": best["epoch"],
        "versions": {m.__name__: getattr(m, "__version__", "?") for m in (srai, torch, pl, h3, np)},
    }, indent=1) + "\n")
    with open(fit / "tags.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "learning_hexagons_with_tag"])
        writer.writerows(zip(tags, (counts[learn] > 0).sum(axis=0).tolist()))
    with open(fit / "epochs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(epochs[0]))
        writer.writeheader()
        writer.writerows(epochs)
    with open(fit / "hexagon_vectors.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["h3", *names])
        for cell, vector in zip(hexagon_ids, vectors):
            writer.writerow([cell, *(repr(float(n)) for n in vector)])

    cities = write_link_columns(res, version, hexagon_ids, vectors, names)
    say(f"wrote level3_{version}.csv for {cities} cities")
    say(f"wrote {fit}/model.pt, settings.json, tags.csv, epochs.csv, hexagon_vectors.csv, train.log")
    (fit / "train.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["hexagons", "count", "train"])
    parser.add_argument("--res", type=int, default=9, help="H3 resolution (9 first, then 10)")
    parser.add_argument("--tags", choices=["jev", "all"], default="jev", help="train: the kept tag list")
    args = parser.parse_args()
    if args.command == "hexagons":
        hexagons(args.res)
    elif args.command == "count":
        count(args.res)
    else:
        train(args.res, args.tags)
