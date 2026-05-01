#!/usr/bin/env bash
# scripts/17b_phi2_resume_from_probe.sh
#
# Resume the Phi2 pipeline from phase 3 (probe build) — phases 1+2 already
# succeeded but phase 3 crashed because (a) tokenizer loader was StableLM-only
# (now fixed in src/models/tokenizer_loader.py) and (b) we passed --n_layers 12
# but Phi2 has 16 MoE layers × 4 experts = 64 cells.
#
# Skips: 01_generate_captions, 02_extract_gate_vectors  (cached on disk).
# Runs:  03 → 04 → 05 → 08 → 18 with the right --n_layers / --n_experts.

set -euo pipefail
cd /home/researcher/cs6384_hallucination/project
PY=/home/researcher/cs6384_hallucination/venv/bin/python
export PYTHONPATH=.

MODEL=LanguageBind/MoE-LLaVA-Phi2-2.7B-4e
TAG=phi2
OUT=results/${TAG}

CAP="$OUT/captions/captions.json"
GATE_DIR="$OUT/gates"
PROBE_DIR="$OUT/probe"

# Sanity: phases 1+2 outputs must exist.
[ -f "$CAP" ] || { echo "ERROR: $CAP missing — run phase 1 first"; exit 1; }
[ "$(ls -A "$GATE_DIR" 2>/dev/null | wc -l)" -gt 100 ] || { echo "ERROR: $GATE_DIR empty — run phase 2 first"; exit 1; }

mkdir -p "$PROBE_DIR" "$OUT/alpha_sweep" "$OUT/mme"

NL=16   # Phi2: 16 MoE layers
NE=4    # 4 experts per layer

echo "=== [Phi2-resume] Phase 3: probe dataset (n_layers=$NL, n_experts=$NE) ==="
"$PY" scripts/03_build_probe_dataset.py \
  --captions_json "$CAP" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts "$NE" --n_layers "$NL"

echo "=== [Phi2-resume] Phase 4: train probe ==="
"$PY" scripts/04_train_probe.py \
  --captions_json "$CAP" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts "$NE" --n_layers "$NL"

echo "=== [Phi2-resume] Phase 5: SES stability ==="
"$PY" scripts/05_stability_analysis.py \
  --captions_json "$CAP" \
  --gate_cache_dir "$GATE_DIR" \
  --output_dir "$PROBE_DIR" \
  --model_path "$MODEL" \
  --n_experts "$NE" --n_layers "$NL" \
  --ses_n_boot 1000 --ses_threshold 0.95 --ses_top_k 10 --ses_seed 0

echo "=== [Phi2-resume] Phase 6: alpha=0.3 intervention on Phi2 SES ==="
"$PY" scripts/08_alpha_sweep.py \
  --model_path "$MODEL" \
  --captions_json "$CAP" \
  --stability_json "$PROBE_DIR/stability.json" \
  --n_images 500 \
  --output_dir "$OUT/alpha_sweep" \
  --alphas 0.3

echo "=== [Phi2-resume] Phase 7: MME-Hallucination ==="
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

echo "=== [Phi2-resume] DONE ==="
ls -la "$OUT"
