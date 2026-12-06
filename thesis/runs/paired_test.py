"""Paired tests between run setups, on val-spatial link scores (added 2026-12-06).

The 3-seed means hide how noisy each comparison is. Two runs with the same seed share their folds (the same
time windows), so their scores can be compared fold by fold: a setup with 3 seeds gives 15 pairs
(seed x fold), one with only seed 42 gives 5. For each comparison A vs B and each score (RMSSE, MASE):

  - mean difference A - B over the pairs (negative: A is better), and in how many pairs A is better
  - a 95% interval of that mean, by resampling the pairs (10,000 times; each comparison has its own generator,
    seeded from its name, so adding or skipping a comparison does not change the others)
  - Wilcoxon signed-rank p (two-sided), and Holm's correction over all comparisons of that score
  - per val city (city_scores.csv): the mean difference over the pairs, and in how many cities A is better

The results are reported descriptively (decided 2026-12-06): the differences, the intervals and the pair and city
counts are the result. p and Holm's p are printed for reference only and are not used to call anything significant.
With 5 pairs the smallest possible Wilcoxon p is 0.0625, so one-seed p values say little.

Val-spatial only: settings are chosen on val-spatial, test-spatial is kept for the final comparison.

    bus-embeddings/.venv/bin/python -I bus-embeddings/thesis/runs/paired_test.py   # from ~/thesis
    ... paired_test.py --out /some/other/folder/check.csv                           # write somewhere else

Writes data/runs/analysis/paired_tests.csv (or --out) and prints a table. Next to it goes <name>.meta.txt: the
date, the git commit of this script's repository (and whether it has uncommitted changes), the Level 3 winner
used, and the run and attempt folders read. The Level 3 winner comes from data/runs/l3_winner.txt.
"""

import argparse

import csv
import glob
import json
import re
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RUNS = Path("/home/abdulbari/thesis/data/runs")
OUT = RUNS / "analysis/paired_tests.csv"
SCORES = ("rmsse", "mase")
BASE_SEED = 0


def l3_winner():
    """The Level 3 setup name from data/runs/l3_winner.txt (line `winner: res9_all`); falls back with a warning."""
    fallback = "L3_res9_all"
    try:
        for line in (RUNS / "l3_winner.txt").read_text().splitlines():
            if line.startswith("winner:"):
                return "L3_" + line.split(":", 1)[1].strip()
    except OSError:
        pass
    print(f"warning: no 'winner:' line in {RUNS / 'l3_winner.txt'}, using {fallback}")
    return fallback


L2, L3 = "L2_top100_jev", l3_winner()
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


READ = set()  # attempt folders read, for the .meta.txt


def runs(setup):
    """{seed: newest successful metrics.json} of one setup folder (data/runs/<setup>/run<N>_seed<S>)."""
    found = {}
    folders = [f for f in glob.glob(f"{RUNS}/{setup}/run*_seed*") if re.search(r"/run\d+_seed\d+$", f)]
    for folder in sorted(folders, key=lambda f: int(re.search(r"/run(\d+)_", f).group(1))):  # run10 after run2
        seed = int(re.search(r"seed(\d+)$", folder).group(1))
        if seed in found:
            continue  # the first run of a seed counts; later reruns of the same seed are repeats
        attempts = [m for m in glob.glob(f"{folder}/attempt_*/metrics.json")
                    if re.fullmatch(r"attempt_\d+", Path(m).parent.name)]
        if attempts:
            found[seed] = max(attempts, key=lambda m: int(Path(m).parent.name[8:]))  # attempt_10 after attempt_2
            READ.add(str(Path(found[seed]).parent))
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


def git_state():
    """Commit of the repository this script runs from, and whether it has uncommitted changes."""
    here = str(Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git repository)"
    return commit + (" (uncommitted changes)" if dirty else " (clean)")


def main():
    ap = argparse.ArgumentParser(description="Paired tests between run setups (val-spatial).")
    ap.add_argument("--out", type=Path, default=OUT, help=f"CSV to write (default: {OUT})")
    out = ap.parse_args().out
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
            rng = np.random.default_rng([BASE_SEED, zlib.crc32(f"{group}|{a}|{b}|{s}".encode())])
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
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'A vs B':42s} {'score':5s} {'n':>3s} {'mean':>8s} {'95% interval':>19s} {'A better':>8s} "
          f"{'p':>6s} {'p Holm':>6s} {'cities':>6s}")
    for r in rows:
        print(f"{r['a'] + ' vs ' + r['b']:42s} {r['score']:5s} {r['pairs']:3d} {r['mean_diff']:+8.4f} "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['a_better']:4d}/{r['pairs']:<3d} {r['p']:6.3f} "
              f"{r['p_holm']:6.3f} {r['cities_a_better']:3d}/{r['cities']}")
    meta = out.with_name(out.stem + ".meta.txt")
    meta.write_text("\n".join([
        f"written: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"script: {Path(__file__).resolve()}",
        f"git commit: {git_state()}",
        f"L3 winner used: {L3}",
        "run folders read:",
        *[f"  {r}" for r in sorted({str(Path(a).parent) for a in READ})],
        "attempt folders read:",
        *[f"  {a}" for a in sorted(READ)],
    ]) + "\n")
    print(f"wrote {out} and {meta.name}")


if __name__ == "__main__":
    main()
