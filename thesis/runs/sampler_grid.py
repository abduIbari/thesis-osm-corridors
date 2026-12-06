"""The city balance sampler grid (2026-12-02): L0, L1 and L2_top100_jev under the sampler off, equal and sqrt.

For each of the 9 setups: mean and standard deviation over seeds 42, 142, 242 of val-spatial link RMSSE and MASE
and test-spatial link RMSSE and MASE, from each run's metrics.json. Then, per seed, the val-spatial difference to
L0 under the same sampler setting. First it prints the three L0 seed 42 runs, which must be identical. The table in
notes/progress.md (2026-12-02) comes from this. Standard library only, reads nothing but metrics.json:

    python3 -I bus-embeddings/thesis/runs/sampler_grid.py      # from ~/thesis

Kept from data/runs/sampler_grid.py (a one-off, written 2026-12-02), rewritten readably with the same output.
"""
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # thesis/common.py; -I leaves the script folder out
from common import DATA  # noqa: E402

RUNS = DATA / "runs"
SCORES = ["val_spatial/link/rmsse", "val_spatial/link/mase", "test_spatial/link/rmsse", "test_spatial/link/mase"]
LEVELS = [("L0", "L0"), ("L1", "L1"), ("L2", "L2_top100_jev")]  # (row name, setup folder)
SEEDS = ["run1_seed42", "run2_seed142", "run3_seed242"]


def scores(run):
    """The four scores of a run folder (data/runs/<setup>/run<N>_seed<S>), from its last attempt."""
    files = sorted(glob.glob(f"{RUNS}/{run}/attempt_*/metrics.json")) or sorted(glob.glob(f"{RUNS}/{run}/metrics.json"))
    metrics = json.load(open(files[-1]))
    metrics = metrics.get("aggregate", metrics)
    return [metrics[s] for s in SCORES]


for run in ["L0/run1_seed42", "L0/run2_seed42", "L0/run5_seed42"]:
    print(run, [round(x, 4) for x in scores(run)])

# Sampler off: L0 seed 42 is run5 (the rerun on the sampler code), the levels are their first three runs.
runs = {("L0", "off"): ["L0/run5_seed42", "L0/run3_seed142", "L0/run4_seed242"],
        ("L1", "off"): [f"L1/{s}" for s in SEEDS],
        ("L2", "off"): [f"L2_top100_jev/{s}" for s in SEEDS]}
for balance in ["equal", "sqrt"]:
    for level, folder in LEVELS:
        runs[level, balance] = [f"{folder}_{balance}/{s}" for s in SEEDS]
values = {key: [scores(r) for r in folders] for key, folders in runs.items()}

print("setting level  valRMSSE(mean±sd)  valMASE  testRMSSE testMASE | paired dRMSSE vs L0 / dMASE vs L0 (val)")
for balance in ["off", "equal", "sqrt"]:
    for level, _ in LEVELS:
        by_score = list(zip(*values[level, balance]))  # [score][seed]
        l0 = list(zip(*values["L0", balance]))

        def spread(i):
            return f"{statistics.mean(by_score[i]):.4f}±{statistics.stdev(by_score[i]):.4f}"

        d_rmsse = [by_score[0][s] - l0[0][s] for s in range(3)]
        d_mase = [by_score[1][s] - l0[1][s] for s in range(3)]
        print(balance, level, spread(0), spread(1), spread(2), spread(3),
              "| dR", [round(v, 4) for v in d_rmsse], "dM", [round(v, 4) for v in d_mase])
