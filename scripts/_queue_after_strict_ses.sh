#!/usr/bin/env bash
# scripts/_queue_after_strict_ses.sh — sequential post-strict-SES experiment chain.
#
# Waits for the strict-SES alpha sweep (PID passed as $1) to exit, then runs
# in order:
#   1. probe-conditional smoke (10 images)         — abort if hook crashes
#   2. probe-conditional full   (500 images)
#   3. random-null smoke         (n_random=1, 10 images)
#   4. random-null full          (n_random=5, 500 images, match_mode=any)
#
# Each step writes its own log under logs/ and its own JSON under results/.
set -uo pipefail

cd /home/researcher/cs6384_hallucination/project
PY=/home/researcher/cs6384_hallucination/venv/bin/python
export PYTHONPATH=.

WAIT_PID="${1:-}"
LOG=logs/queue_after_strict_ses.log
mkdir -p logs

echo "=== queue started $(date) waiting on PID=$WAIT_PID ===" > "$LOG"

if [ -n "$WAIT_PID" ]; then
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
fi
echo "=== predecessor exited at $(date) ===" >> "$LOG"

# Smoke-test probe-conditional (abort if it errors out)
echo "" >> "$LOG"
echo "=== step 1: probe-conditional SMOKE (10 imgs) at $(date) ===" >> "$LOG"
"$PY" scripts/31_probe_conditional_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --probe_inference_npz results/probe/probe_inference.npz \
    --n_images 10 \
    --output_dir results/probe_conditional_smoke \
    --alpha 0.3 \
    --threshold 0.5 \
    >> "$LOG" 2>&1
SMOKE_RC=$?
echo "smoke exit=$SMOKE_RC" >> "$LOG"
if [ "$SMOKE_RC" -ne 0 ]; then
    echo "=== ABORT: smoke failed, skipping full runs ===" >> "$LOG"
    exit "$SMOKE_RC"
fi

# Full probe-conditional
echo "" >> "$LOG"
echo "=== step 2: probe-conditional FULL (500 imgs) at $(date) ===" >> "$LOG"
"$PY" scripts/31_probe_conditional_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --probe_inference_npz results/probe/probe_inference.npz \
    --n_images 500 \
    --output_dir results/probe_conditional \
    --alpha 0.3 \
    --threshold 0.5 \
    >> "$LOG" 2>&1
PROBE_RC=$?
echo "probe-cond full exit=$PROBE_RC" >> "$LOG"

# Random-null smoke
echo "" >> "$LOG"
echo "=== step 3: random-null SMOKE (n_random=1 n_images=10) at $(date) ===" >> "$LOG"
"$PY" scripts/28_random_target_null.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --n_images 10 --n_random 1 --match_mode any \
    --output_dir results/random_null_smoke \
    --alpha 0.3 \
    --seed 0 \
    >> "$LOG" 2>&1
NULL_SMOKE_RC=$?
echo "null smoke exit=$NULL_SMOKE_RC" >> "$LOG"
if [ "$NULL_SMOKE_RC" -ne 0 ]; then
    echo "=== ABORT: null-smoke failed ===" >> "$LOG"
    exit "$NULL_SMOKE_RC"
fi

# Random-null full
echo "" >> "$LOG"
echo "=== step 4: random-null FULL (n_random=5 n_images=500) at $(date) ===" >> "$LOG"
"$PY" scripts/28_random_target_null.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --n_images 500 --n_random 5 --match_mode any \
    --output_dir results/random_null \
    --alpha 0.3 \
    --seed 0 \
    >> "$LOG" 2>&1
NULL_RC=$?
echo "null full exit=$NULL_RC" >> "$LOG"

echo "" >> "$LOG"
echo "=== queue done at $(date) ===" >> "$LOG"
