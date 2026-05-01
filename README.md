# MoE-VLM — Routing-Based Probing and Soft α-Scale Intervention for Object Hallucination in MoE Vision-Language Models

A study of object hallucination in Mixture-of-Experts vision-language models (MoE-LLaVA-StableLM-1.6B-4e and MoE-LLaVA-Phi2-2.7B-4e). Linear probes on per-token gate vectors detect hallucination tokens at AUROC 0.781; bootstrap stability analysis identifies a small target set of experts; a soft α-scale intervention applied at inference time (α = 0.3) reduces CHAIR-i on COCO val2014 with fluency preserved. Authored by Sabbir Ahmed, UT Dallas, CS 6384, Spring 2026.

## Headline numbers

| Metric | Value | Source |
|---|---|---|
| Probe AUROC (gate-vector LogReg, holdout) | 0.781 | `results/probe/probe_metrics.json` |
| Logit-trained probe AUROC (LightGBM, upper bound) | 0.864 | `results/probe/comparison.json` |
| Δ CHAIR-i (probe-conditional α=0.3, unified eval) | −15.5%, McNemar p = 0.036 | `results/unified_primitive/summary.json` |
| Δ CHAIR-i (separately-baselined soft α=0.3) | −21.4%, 95% CI [−35.0%, −6.2%], p = 0.011 | `results/alpha_sweep/summary.json` |
| MME-Hallucination existence subscore | 180 → 190 (+10 points) | `results/mme/baseline.json`, `results/mme/alpha_0.3.json` |
| Cross-model layer-4 hits | StableLM L4·E1 and Phi2 L4·E3 | `results/probe/stability.json`, `results/phi2/probe/stability.json` |
| Random-null control (5 sets, mean) | Δ = −4.0%, all individually non-significant | `results/random_null/summary.json` |

## What's in this repo

```
src/         Python package: model wrappers, probing, intervention primitives, evaluation, data builders
scripts/     Numbered scripts (01_…44_…) that produced every JSON sidecar and figure under results/
tests/       Pytest suite — 45 tests covering probe math, bootstrap π, intervention hooks, CHAIR labeler
docs/        REPORT.md (paper draft), AUDIT.md (lab notebook), BLOG.md (Q&A explanation), feedback.md (external critique)
papers/      LaTeX template + proposal version under papers/cvpr2026/
results/     JSON sidecars, figures (PDF + PNG), HTML dashboards, demo video, slide deck
```

## Models, datasets, evaluations

- Models: `LanguageBind/MoE-LLaVA-StableLM-1.6B-4e` and `LanguageBind/MoE-LLaVA-Phi2-2.7B-4e` (12 MoE layers × 4 experts, top-2 routing).
- Captioning data: COCO val2014, 500 images sampled with the prompt "Please describe this image in one sentence, naming the objects you see."
- Hallucination metric: CHAIR-i (positional variant) over MS-COCO 80-class object set with inflect + WordNet lemmatization.
- MME-Hallucination: 240 image-question pairs across existence, count, position, color subscores.
- POPE: random / popular / adversarial splits with binary yes/no answer scoring.

## Reproduce the headline number

```bash
# 1. Set up environment (Python 3.10+).
pip install -r requirements.txt
# `pycocotools` is needed only for tests/test_coco_loader.py and is GPU-side only.

# 2. Run the unified primitive eval that produces the −15.5% probe-conditional headline.
#    On the DGX Spark wrapper:
python scripts/dgx_run.py --cmd "
PYTHONPATH=. python scripts/30_unified_primitive_eval.py \
  --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
  --captions_json results/captions/captions.json \
  --stability_json results/probe/stability.json \
  --probe_inference_npz results/probe/probe_inference.npz \
  --n_images 500 --output_dir results/unified_primitive \
  --alpha 0.3 --threshold 0.5"

#    Without DGX, invoke the underlying script directly on any GPU box that has
#    moellava + deepspeed installed and the COCO val2014 images mounted:
PYTHONPATH=. python scripts/30_unified_primitive_eval.py \
  --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
  --captions_json results/captions/captions.json \
  --stability_json results/probe/stability.json \
  --probe_inference_npz results/probe/probe_inference.npz \
  --n_images 500 --output_dir results/unified_primitive \
  --alpha 0.3 --threshold 0.5

# 3. Re-render the dashboard from the JSON sidecars.
PYTHONPATH=. python scripts/44_dashboard_html.py
```

All numerical results are reproducible from JSON sidecars under `results/` — re-running the model is only needed to regenerate captions.

## Documentation

- `docs/REPORT.md` — formal CVPR-style 8-section paper draft (562 lines)
- `docs/AUDIT.md` — append-only lab notebook with every experiment, every JSON pointer (1154 lines)
- `docs/BLOG.md` — Q&A blog explaining each finding conversationally (1165 lines)
- `docs/feedback.md` — external critique of the project
- `docs/references/baseline_numbers.json` — verbatim OPERA + VCD numbers from the original papers
- `docs/references/literature_notes.md` — related-work survey
- `papers/cvpr2026/` — LaTeX template + the proposal version of the paper

## Live visualizations

- `results/figures/index.html` — landing dashboard with cards, embedded figures, navigation
- `results/figures/before_after_v2.html` — 500 images × 4 primitives qualitative viewer
- `results/figures/routing_trace.html` — per-token probe-score trace on cherry-picked images
- `results/figures/null_distribution.pdf` — random-null vs SES forest plot
- `results/figures/ses_heatmap.pdf` — bootstrap-π heatmap on both models
- `results/figures/primitive_target_grid.pdf` — primitive × target ablation
- `results/figures/two_model_results.pdf` — StableLM vs Phi2 side-by-side
- `results/figures/expert_dossier.pdf` — top-routed tokens per SES expert
- `results/figures/demo.mp4` — 37-second presentation demo
- `results/figures/presentation.pptx` — 9-slide deck

## Repo conventions

- Numerical convention: `Δ CHAIR-i (%) = (intervention − baseline) / baseline × 100` — negative is better.
- "Strict SES" vs "fallback target_set": StableLM strict = `{4, 47}` at π = 1.0; the `target_set` `{4, 17, 47}` includes the near-threshold cell `17` (π = 0.933) by the top-3 fallback rule.
- Bootstrap CIs reported as `[lower%, upper%]`.
- McNemar p-values reported alongside every Δ that has one.

## Tests

```bash
PYTHONPATH=. pytest tests/ --ignore=tests/test_coco_loader.py -q
```

This should report 45 passed. The excluded test requires `pycocotools` which is GPU-side only.

## License

MIT, see LICENSE.

## Citation

See CITATION.cff.
