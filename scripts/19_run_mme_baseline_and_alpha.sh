#!/usr/bin/env bash
# scripts/19_run_mme_baseline_and_alpha.sh
#
# MME-Hallucination eval on StableLM model:
#   1. Baseline (no intervention)
#   2. α=0.3 with SES targets {4, 17, 47}
#
# Loads MME from `lmms-lab/MME` HuggingFace dataset (no manual download needed).
# Estimated DGX time: ~15 min total (240 image-pairs × 2 conditions × ~2s each).

set -euo pipefail
cd /home/researcher/cs6384_hallucination/project
PY=/home/researcher/cs6384_hallucination/venv/bin/python
export PYTHONPATH=.

MODEL=LanguageBind/MoE-LLaVA-StableLM-1.6B-4e
OUT=results/mme

mkdir -p "$OUT"

echo "=== MME baseline ==="
"$PY" scripts/18_mme_hallucination_eval.py \
  --model_path "$MODEL" \
  --output "$OUT/baseline.json" \
  --condition baseline

echo "=== MME alpha=0.3 on SES {4,17,47} ==="
"$PY" scripts/18_mme_hallucination_eval.py \
  --model_path "$MODEL" \
  --stability_json results/probe/stability.json \
  --alpha 0.3 \
  --output "$OUT/alpha_0.3.json" \
  --condition intervened

echo "=== ALL DONE ==="
ls -la "$OUT"
