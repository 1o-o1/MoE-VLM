#!/usr/bin/env bash
# Wait for MME eval to finish, then run the Phi2 pipeline.
set -uo pipefail

cd /home/researcher/cs6384_hallucination/project
LOG=logs/phi2_queued.log
mkdir -p logs

echo "=== Phi2 queue started $(date) ===" > "$LOG"

while pgrep -f '18_mme_hallucination_eval.py' >/dev/null 2>&1 \
   || pgrep -f '19_run_mme_baseline_and_alpha.sh' >/dev/null 2>&1; do
    sleep 30
done

echo "=== MME finished, starting Phi2 at $(date) ===" >> "$LOG"
bash scripts/17_run_phi2_pipeline.sh >> "$LOG" 2>&1
echo "=== Phi2 done at $(date) ===" >> "$LOG"
