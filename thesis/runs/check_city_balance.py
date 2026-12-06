"""Checks of the train-city-balance sampler switch on small made-up data.

1. city_quotas: shares, the short-city rule and the totals.
2. Switch off: the same batches as Horn's original iterator (loaded from the
   main checkout, ORIGINAL below), with the same seed.
3. Switch equal and sqrt: each pass draws exactly the logged quota per city
   and kind, with no repeats inside a pass, fresh rows in the next pass, and
   the same subsample size and link/stop split as off.
4. The dataset keeps the city of every dwell row, also where the bus did not stop.

Usage (from the worktree, so its code is imported):
    PYTHONPATH=src ../bus-embeddings/.venv/bin/python thesis/runs/check_city_balance.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bus_embeddings.data.proxy_task_dataset import (
    ProxyTaskBatchIterator,
    RawObservationProxyDataset,
    city_quotas,
)

# Horn's untouched file (git worktree at his commit b998af8). The main checkout's copy now holds the sampler, so
# comparing "switch off" against it would compare patched code with itself.
ORIGINAL = Path("/home/abdulbari/thesis/data/memcheck/horn_original/src/bus_embeddings/data/proxy_task_dataset.py")
if not ORIGINAL.exists():
    sys.exit(f"missing {ORIGINAL}\nrecreate it from ~/thesis/bus-embeddings: "
             "git worktree add ../data/memcheck/horn_original b998af8")
failures = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


# --- 1. city_quotas -------------------------------------------------------
q = city_quotas(np.array([1000, 1000, 1000, 10]), np.ones(4), 400)
check(q.tolist() == [130, 130, 130, 10], f"equal, short city gives all, rest shared: {q.tolist()}")
q = city_quotas(np.array([1000, 1000, 1000]), np.ones(3), 100)
check(q.sum() == 100 and q.max() - q.min() <= 1, f"equal, rounding sums to total: {q.tolist()}")
q = city_quotas(np.array([900, 100]), np.sqrt([900, 100]), 80)
check(q.tolist() == [60, 20], f"sqrt shares 3:1: {q.tolist()}")
q = city_quotas(np.array([5, 0, 7]), np.ones(3), 100)
check(q.tolist() == [5, 0, 7], f"total above all rows gives all rows: {q.tolist()}")
q = city_quotas(np.array([10, 50, 1000]), np.ones(3), 300)
check(q.tolist() == [10, 50, 240], f"two short cities in a row: {q.tolist()}")


# --- made-up dataset ------------------------------------------------------
def make_frames(rng: np.random.Generator):
    """3 cities of very different size; city C is tiny. Rows in city order, like the files."""
    sizes = {"GM_A": (6000, 6500), "GM_B": (2500, 2400), "GM_C": (40, 30)}
    links = [f"L{i}" for i in range(30)]
    stops = [f"S{i}" for i in range(20)]
    travel, dwell = [], []
    t0 = pd.Timestamp("2023-01-02", tz="UTC")
    for city, (n_t, n_d) in sizes.items():
        travel.append(pd.DataFrame({
            "from_time": t0 + pd.to_timedelta(rng.integers(0, 10**6, n_t), unit="s"),
            "travel_time": rng.uniform(30, 300, n_t),
            "link": rng.choice(links, n_t),
            "municipality": city,
        }))
        dwell.append(pd.DataFrame({
            "stop": rng.choice(stops, n_d),
            "from_time": t0 + pd.to_timedelta(rng.integers(0, 10**6, n_d), unit="s"),
            # about a third of the dwell rows: the bus did not stop
            "travel_time": np.where(rng.random(n_d) < 0.35, 0.0, rng.uniform(1, 60, n_d)),
            "municipality": city,
        }))
    link_nodes = pd.DataFrame({"id": links})
    stop_nodes = pd.DataFrame({"id": [f"stop_{s}" for s in stops]})
    freeflow = {lk: 60.0 for lk in links}
    return pd.concat(travel, ignore_index=True), pd.concat(dwell, ignore_index=True), link_nodes, stop_nodes, freeflow


def make_dataset(module, keep: bool):
    df_t, df_d, ln, sn, ff = make_frames(np.random.default_rng(0))
    kwargs = {"keep_city_codes": True} if keep else {}
    return module.RawObservationProxyDataset(df_t, df_d, ln, sn, ff, freeflow_ratio=True, **kwargs), df_d


def batches(it, seed: int):
    torch.manual_seed(seed)
    return [b for b in it]


# --- 2. switch off == original --------------------------------------------
spec = importlib.util.spec_from_file_location("original_ptd", ORIGINAL)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

ds_new, _ = make_dataset(sys.modules[RawObservationProxyDataset.__module__], keep=False)
ds_old, _ = make_dataset(original, keep=False)
for seed in (42, 43):
    new = batches(ProxyTaskBatchIterator(ds_new, 512, shuffle=True, subsample=0.1), seed)
    new += batches(ProxyTaskBatchIterator(ds_new, 512, shuffle=True, subsample=0.1), seed + 100)
    old = batches(original.ProxyTaskBatchIterator(ds_old, 512, shuffle=True, subsample=0.1), seed)
    old += batches(original.ProxyTaskBatchIterator(ds_old, 512, shuffle=True, subsample=0.1), seed + 100)
    same = len(new) == len(old) and all(
        all((a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
            for a, b in zip(bn, bo))
        for bn, bo in zip(new, old)
    )
    check(same, f"switch off gives the same batches as the original iterator (seed {seed})")
ds_keep, df_dwell = make_dataset(sys.modules[RawObservationProxyDataset.__module__], keep=True)
same = all(torch.equal(a, b) for a, b in zip(ds_keep._link_targets, ds_new._link_targets)) and \
    torch.equal(ds_keep._stop_targets, ds_new._stop_targets)
check(same, "keep_city_codes leaves the samples unchanged")
check(ds_new.link_city_codes is None and ds_new.stop_city_codes is None, "no city codes without keep_city_codes")

# --- 4. city codes cover all dwell rows ------------------------------------
codes = ds_keep.stop_city_codes
check(codes is not None and codes.numel() == ds_keep.num_stop_samples, "a city code for every dwell row")
want = pd.Categorical(df_dwell["municipality"], categories=ds_keep.city_names).codes
check(codes is not None and np.array_equal(codes.numpy(), want), "dwell city codes match the rows, stopped or not")
check(len(ds_keep.stop_municipalities) < ds_keep.num_stop_samples,
      "stop_municipalities (scoring) still holds stopped rows only")

# --- 3. equal and sqrt ----------------------------------------------------
off = ProxyTaskBatchIterator(ds_keep, 512, shuffle=True, subsample=0.1)
for mode in ("equal", "sqrt"):
    torch.manual_seed(7)
    it = ProxyTaskBatchIterator(ds_keep, 512, shuffle=True, subsample=0.1, city_balance=mode)
    check(it._n_used == off._n_used and len(it) == len(off), f"{mode}: same samples per pass as off ({it._n_used})")
    check(abs(int(it._link_quota.sum()) - off._n_used * ds_keep.num_link_samples / len(ds_keep)) <= 1,
          f"{mode}: link/stop split as off")
    seen = []
    for _ in range(3):
        perm = it._balanced_perm()
        is_link = perm < ds_keep.num_link_samples
        lc = np.bincount(ds_keep.link_city_codes[perm[is_link]].long().numpy(), minlength=3)
        sc = np.bincount(ds_keep.stop_city_codes[perm[~is_link] - ds_keep.num_link_samples].long().numpy(), minlength=3)
        check(np.array_equal(lc, it._link_quota) and np.array_equal(sc, it._stop_quota),
              f"{mode}: drawn per city = quota (travel {lc.tolist()}, dwell {sc.tolist()})")
        check(perm.unique().numel() == perm.numel(), f"{mode}: no repeats inside a pass")
        seen.append(set(perm.tolist()))
    check(seen[0] != seen[1], f"{mode}: next pass draws other rows")
    if mode == "equal":
        n_c = (ds_keep.link_city_codes == 2).sum().item()
        check(it._link_quota[2] == n_c, f"equal: tiny city GM_C gives all {n_c} travel rows")
        check(abs(int(it._link_quota[0]) - int(it._link_quota[1])) <= 1, "equal: the two big cities get the same")
    # batches still split link/stop by index as before
    total = sum(b[0].numel() + b[3].numel() for b in it)
    check(total == it._n_used, f"{mode}: batches hold {total} samples")

print()
print("ALL OK" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
