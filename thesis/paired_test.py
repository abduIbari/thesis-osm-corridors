"""Paired tests between run setups, on val-spatial link scores (added 2026-12-06).

The 3-seed means hide how noisy each comparison is. Two runs with the same seed share their folds (the same
time windows), so their scores can be compared fold by fold: a setup with 3 seeds gives 15 pairs
(seed x fold), one with only seed 42 gives 5. For each comparison A vs B and each score (RMSSE, MASE):

  - mean difference A - B over the pairs (negative: A is better), and in how many pairs A is better
  - a 95% interval of that mean, by resampling the pairs (10,000 times, fixed seed)
  - Wilcoxon signed-rank p (two-sided), and Holm's correction over all comparisons of that score
  - per val city (city_scores.csv): the mean difference over the pairs, and in how many cities A is better

Val-spatial only: settings are chosen on val-spatial, test-spatial is kept for the final comparison.
With 5 pairs the smallest possible Wilcoxon p is 0.0625, so one-seed comparisons can't pass 0.05.

    bus-embeddings/.venv/bin/python -I bus-embeddings-l3/thesis/paired_test.py   # from ~/thesis

Writes data/runs/analysis/paired_tests.csv and prints a table.
"""

import csv
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RUNS = Path("/home/abdulbari/thesis/data/runs")
OUT = RUNS / "analysis/paired_tests.csv"
SCORES = ("rmsse", "mase")
L2, L3 = "L2_top100_jev", "L3_res9_all"
COMPARISONS = [  # (A, B, group)
    *[(lv, "L0", "level vs L0") for lv in ("L1", L2, "L2_top500_jev", "L2_top100_all", "L2_top500_all",
                                            "L3_res8_jev", "L3_res8_all", "L3_res9_jev", L3, "L3_res10_jev",
                                            "L3_res10_all")],
    (L2, "L1", "level vs level"), (L3, L2, "level vs level"), (L3, "L3_res9_jev", "level vs level"),
    (L2, "L2_top500_jev", "level vs level"),
    *[(f"{lv}_{b}", f"L0_{b}", "level vs L0, same sampler") for b in ("equal", "sqrt") for lv in ("L1", L2, L3)],
    *[(f"{lv}_{b}", lv, "sampler vs off") for lv in ("L0", "L1", L2, L3) for b in ("equal", "sqrt")],
    *[(f"{lv}_{e}", lv, "stop circle vs 500 m") for lv in ("L0", "L1", L2, L3) for e in ("nocircle", "200m")],
]


def runs(setup):
    """{seed: newest successful metrics.json} of one setup folder (data/runs/<setup>/run<N>_seed<S>)."""
    found = {}
    for folder in sorted(glob.glob(f"{RUNS}/{setup}/run*_seed*")):
        metrics = sorted(glob.glob(f"{folder}/attempt_*/metrics.json"))
        if metrics:
            found.setdefault(int(re.search(r"seed(\d+)$", folder).group(1)), metrics[-1])  # first run of a seed
    return found


def fold_scores(setup):
    """{(seed, fold): {score: value}} from metrics.json."""
    out = {}
    for seed, path in runs(setup).items():
        for i, fold in enumerate(json.load(open(path))["folds"], 1):
            out[seed, i] = {s: fold[f"val_spatial/link/{s}"] for s in SCORES}
    return out


def city_scores(setup):
    """{(seed, fold, city): {score: value}} from city_scores.csv next to the run."""
    out = {}
    for seed, path in runs(setup).items():
        table = Path(path).parents[1] / "city_scores.csv"
        if not table.exists():
            continue
        for row in csv.DictReader(open(table)):
            if row["subset"] == "val_spatial":
                out[seed, int(row["fold"]), row["city"]] = {s: float(row[s]) for s in SCORES}
    return out


def holm(p):
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main():
    rng = np.random.default_rng(0)
    rows = []
    for a, b, group in COMPARISONS:
        fa, fb = fold_scores(a), fold_scores(b)
        keys = sorted(set(fa) & set(fb))
        if not keys:
            continue
        ca, cb = city_scores(a), city_scores(b)
        cities = sorted({k[2] for k in set(ca) & set(cb)})
        for s in SCORES:
            d = np.array([fa[k][s] - fb[k][s] for k in keys])
            boot = d[rng.integers(0, len(d), (10_000, len(d)))].mean(axis=1)
            per_city = [np.mean([ca[k][s] - cb[k][s] for k in set(ca) & set(cb) if k[2] == c]) for c in cities]
            rows.append({
                "group": group, "a": a, "b": b, "score": s, "seeds": len({k[0] for k in keys}), "pairs": len(d),
                "mean_diff": d.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                "a_better": int((d < 0).sum()), "p": wilcoxon(d).pvalue if np.any(d) else 1.0,
                "cities_a_better": sum(x < 0 for x in per_city), "cities": len(cities),
                "per_city": " ".join(f"{c}:{x:+.4f}" for c, x in zip(cities, per_city)),
            })
    for s in SCORES:
        mine = [r for r in rows if r["score"] == s]
        for r, adj in zip(mine, holm(np.array([r["p"] for r in mine]))):
            r["p_holm"] = adj
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'A vs B':42s} {'score':5s} {'n':>3s} {'mean':>8s} {'95% interval':>19s} {'A better':>8s} "
          f"{'p':>6s} {'p Holm':>6s} {'cities':>6s}")
    for r in rows:
        print(f"{r['a'] + ' vs ' + r['b']:42s} {r['score']:5s} {r['pairs']:3d} {r['mean_diff']:+8.4f} "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['a_better']:4d}/{r['pairs']:<3d} {r['p']:6.3f} "
              f"{r['p_holm']:6.3f} {r['cities_a_better']:3d}/{r['cities']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
