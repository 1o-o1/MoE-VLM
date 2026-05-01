#!/usr/bin/env bash
# scripts/20_setup_mme_dataset.sh
#
# One-time setup: download MME benchmark to data/MME on DGX. Run before
# scripts/19_run_mme_baseline_and_alpha.sh.
#
# MME is hosted on HuggingFace at lmms-lab/MME (mirror of the original
# Google-Drive distribution). Total size ≈ 1.4 GB across 14 perception +
# 4 cognition subtasks. We only need the 4 hallucination subtasks
# (existence/count/position/color) for our paper.
#
# Run via: python scripts/dgx_run.py --cmd "bash scripts/20_setup_mme_dataset.sh"

set -euo pipefail
cd /home/researcher/cs6384_hallucination/project
PY=/home/researcher/cs6384_hallucination/venv/bin/python
export PYTHONPATH=.

DEST=data/MME
mkdir -p "$DEST"
cd "$DEST"

if [ -d MME_Benchmark_release_version ] && \
   [ -d MME_Benchmark_release_version/existence ]; then
    echo "[mme-setup] already present, skipping"
    ls -la MME_Benchmark_release_version/existence | head -5
    exit 0
fi

echo "[mme-setup] downloading from HuggingFace lmms-lab/MME ..."
"$PY" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='lmms-lab/MME',
    repo_type='dataset',
    local_dir='.',
    allow_patterns=[
        'MME_Benchmark_release_version/existence/*',
        'MME_Benchmark_release_version/count/*',
        'MME_Benchmark_release_version/position/*',
        'MME_Benchmark_release_version/color/*',
    ],
)
"

echo "[mme-setup] done"
find MME_Benchmark_release_version -maxdepth 2 -type d
echo "image counts per subtask:"
for SUB in existence count position color; do
    SDIR="MME_Benchmark_release_version/$SUB"
    [ -d "$SDIR" ] && echo "  $SUB: $(find "$SDIR" -name '*.jpg' -o -name '*.png' | wc -l) images"
done
