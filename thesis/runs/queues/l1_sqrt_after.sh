#!/usr/bin/env bash
# Rest of sqrt_queue.sh for today (2026-11-30): wait for L1_sqrt seed 42, then its per-city scores.
# L2_top100_jev sqrt seed 42 moved to tomorrow (user's choice).
cd ~/thesis || exit 1
R=data/runs/L1_sqrt/run1_seed42
P=$(cat $R/runner.pid)
while [ -e /proc/$P ]; do sleep 60; done
echo "$(date '+%F %T') end $R"
if grep -q "attempts failed" "$R/summary.md"; then echo "STOPPED: $R failed"; exit 1; fi
echo "$(date '+%F %T') city scores $R"
bus-embeddings/.venv/bin/python bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
echo "$(date '+%F %T') DONE"
