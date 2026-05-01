#!/usr/bin/env bash
# scripts/17_run_phi2_pipeline.sh — full pipeline rerun on Phi2-2.7B-4e.
#
# Tests cross-model generalization of the {4, 17, 47} hallucination claim.
# Phi2 has the same 12-MoE-layer × 4-expert architecture, so flat_idx semantics
# transfer; the SES survivor set may be a different subset (that's the point).

set -euo pipefail
cd /home/researcher/cs6384_hallucination/project
PY=/home/researcher/cs6384_hallucination/venv/bin/python
export PYTHONPATH=.

MODEL=LanguageBind/MoE-LLaVA-Phi2-2.7B-4e
TAG=phi2
OUT=results/${TAG}

CAP_DIR="$OUT/captions"
GATE_DIR="$OUT/gates"
PROBE_DIR="$OUT/probe"

mkdir -p "$CAP_DIR" "$GATE_DIR" "$PROBE_DIR"

echo "=== [Phi2] Phase 1: caption generation (500 imgs) ==="
"$PY" scripts/01_generate_captions.py \
  --model_path "$MODEL" \
  --images_dir data/coco/val2014 \
  --annotations_path data/coco/annotations/instances_val2014.json \
  --n_images 500 \
  --output_dir "$CAP_DIR" \
  --html_output "$CAP_DIR/visualizations.html"

echo "=== [Phi2] Phase 2: gate extraction ==="
"$PY" scripts/02_extract_gate_vectors.py \
  --model_path "$MODEL" \
  --captions_json "$CAP_DIR/captions.json" \
  --gate_cache_dir "$GATE_DIR"

echo "=== [Phi2] Phase 3: probe dataset build ==="
"$PY" scripts/03_build_probe_dataset.py \
  --captions_json "$CAP_DIR/captions.json" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts 4 --n_layers 12

echo "=== [Phi2] Phase 4: train probe ==="
"$PY" scripts/04_train_probe.py \
  --captions_json "$CAP_DIR/captions.json" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts 4 --n_layers 12

echo "=== [Phi2] Phase 5: SES stability analysis ==="
"$PY" scripts/05_stability_analysis.py \
  --captions_json "$CAP_DIR/captions.json" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts 4 --n_layers 12 \
  --ses_n_boot 1000 --ses_threshold 0.95 --ses_top_k 10 --ses_seed 0

echo "=== [Phi2] Phase 6: alpha=0.3 intervention on Phi2 SES targets ==="
"$PY" scripts/08_alpha_sweep.py \
  --model_path "$MODEL" \
  --captions_json "$CAP_DIR/captions.json" \
  --stability_json "$PROBE_DIR/stability.json" \
  --n_images 500 \
  --output_dir "$OUT/alpha_sweep" \
  --alphas 0.3

echo "=== [Phi2] Phase 7: MME-Hallucination eval (baseline + alpha=0.3) ==="
"$PY" scripts/18_mme_hallucination_eval.py \
  --model_path "$MODEL" \
  --output "$OUT/mme/baseline.json" \
  --condition baseline
"$PY" scripts/18_mme_hallucination_eval.py \
  --model_path "$MODEL" \
  --stability_json "$PROBE_DIR/stability.json" \
  --alpha 0.3 \
  --output "$OUT/mme/alpha_0.3.json" \
  --condition intervened

echo "=== [Phi2] DONE ==="
ls -la "$OUT"
