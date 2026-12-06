# Training queues (record)

Copies of the queue scripts that started the training runs, taken from `data/runs/` on 2026-12-06. The originals stay there next to their logs; these are a snapshot. Each one runs a
list of runs through `run_logged.py`, one after another, from `~/thesis`. They are kept as a record of what ran in
which order. They use the paths from before the cleanup (`bus-embeddings/thesis/run_logged.py` and so on, now under
`thesis/runs/`, `thesis/features/` and `thesis/graph/`), so don't run them as they are. A new queue starts from
`.claude/skills/run-training/SKILL.md` or REPRODUCE.md section 4.

| Script | Date | What |
| --- | --- | --- |
| `seed_queue.sh` | 2026-11-17 | The first extra seeds (four runs) |
| `b_queue.sh` | 2026-11-21 | Experiment B: the three levels with Horn's 500 m stop circles off |
| `c_queue.sh` | 2026-11-21 | Experiment C: the three levels with the circles recounted at 200 m |
| `l2_queue.sh` | 2026-11-22 | L2_top100_jev seeds 142 and 242, then L2_top500_jev (trial first) |
| `l2_rest_queue.sh` | 2026-11-24 | L2_top500_jev seeds 142 and 242, then the two `_all` versions |
| `equal_queue.sh` | 2026-11-30 | Sampler `equal` for L0, L1, L2_top100_jev (replaced by the next one) |
| `equal_sqrt_queue.sh` | 2026-11-30 | The rest of the `equal` runs at seed 42, then L0 `sqrt` |
| `sqrt_queue.sh` | 2026-11-30 | Sampler `sqrt` for L1 and L2_top100_jev, seed 42 |
| `l1_sqrt_after.sh` | 2026-11-30 | Waits for L1_sqrt seed 42, then its per-city scores |
| `seeds_queue.sh` | 2026-12-01 | Sampler runs at seeds 142 and 242 (paused partway) |
| `pause_after.sh` | 2026-12-01 | Waits for the run going at the pause, then its per-city scores |
| `rest_queue.sh` | 2026-12-01 | The rest of `seeds_queue.sh` after the pause |
| `l3_queue.sh` | 2026-12-04 | Level 3 screening at seed 42 (replaced by the next one) |
| `l3_queue2.sh` | 2026-12-05 | Level 3, four versions at three seeds (replaced by the next one) |
| `l3_queue3.sh` | 2026-12-06 | Level 3, the full grid of six versions; finished runs are skipped |

The run each script started is in its `data/runs/<setup>/run<N>_seed<S>/summary.md`; `data/runs/README.md` lists them
all.
