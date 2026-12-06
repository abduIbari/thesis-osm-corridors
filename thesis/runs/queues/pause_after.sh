#!/usr/bin/env bash
# 2026-12-01: the user paused seeds_queue.sh after L1_sqrt seed 142. Wait for that run, then its per-city scores.
cd ~/thesis || exit 1
R=data/runs/L1_sqrt/run2_seed142
P=$(cat $R/runner.pid)
while [ -e /proc/$P ]; do sleep 60; done
echo "$(date '+%F %T') end $R"
if grep -q "attempts failed" "$R/summary.md"; then echo "STOPPED: $R failed"; exit 1; fi
echo "$(date '+%F %T') city scores $R"
bus-embeddings/.venv/bin/python bus-embeddings/thesis/city_scores.py "$R" 2>&1 | grep -E "CHECK|Error|no "
echo "$(date '+%F %T') PAUSED: 7 runs left, see rest_queue.sh"
