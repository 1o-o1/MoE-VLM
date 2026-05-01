#!/usr/bin/env python
# scripts/10_visualize_phase6.py
"""
Phase 6: regenerate all paper figures from the best-alpha run (=0.3).

Inputs:
  results/alpha_sweep/alpha_0.3.json   (keys: summary, per_image)
  results/probe/probe_dataset.pt       (X: (N, 48), y: (N,))
  results/probe/probe_weights.npy      (48,)
  results/alpha_sweep/summary_combined.json   (metadata: targets, best_alpha)

Outputs (overwrites):
  results/figures/gate_heatmap.pdf          (12 MoE layers x 4 experts)
  results/figures/probe_weights.pdf         (12 x 4)
  results/figures/intervention_bar.pdf      (baseline vs alpha=0.3)
  results/figures/before_after.html         (sorted: fixed -> improved -> ...)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.viz.routing_heatmap import plot_gate_heatmap
from src.viz.caption_highlight import write_before_after_html

# Local import of bar + weights plotting helpers from 07_visualize.py
# (filename starts with a digit so regular `import scripts.07_visualize` fails)
import importlib.util
import sys

_SPEC = importlib.util.spec_from_file_location(
    "_viz07", Path(__file__).resolve().parent / "07_visualize.py"
)
_viz07 = importlib.util.module_from_spec(_SPEC)
sys.modules["_viz07"] = _viz07
_SPEC.loader.exec_module(_viz07)
plot_intervention_bar = _viz07.plot_intervention_bar
plot_probe_weights = _viz07.plot_probe_weights


# MoE-LLaVA-StableLM-1.6B-4e: 12 MoE layers (every other layer in a 24-layer stack),
# 4 experts per MoE layer. Probe feature vector is 12*4 = 48.
N_LAYERS = 12
N_EXPERTS = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha_json", default="results/alpha_sweep/alpha_0.3.json")
    p.add_argument("--combined_summary",
                   default="results/alpha_sweep/summary_combined.json")
    p.add_argument("--probe_dir", default="results/probe")
    p.add_argument("--output_dir", default="results/figures")
    p.add_argument("--n_layers", type=int, default=N_LAYERS)
    p.add_argument("--n_experts", type=int, default=N_EXPERTS)
    return p.parse_args()


def _build_results_summary(alpha_payload: dict, combined: dict) -> dict:
    """Synthesize the dict shape expected by plot_intervention_bar + HTML writer."""
    row = alpha_payload["summary"]
    recs = alpha_payload["per_image"]
    # Extra counters for the HTML summary block
    improved = sum(1 for r in recs if r["delta_chair_i"] > 0
                   and not (r["baseline"]["chair_i"] > 0 and r["intervention"]["chair_i"] == 0))
    worsened = sum(1 for r in recs if r["delta_chair_i"] < 0)
    return {
        "scale_factor": row["alpha"],
        "baseline_mean_chair_i": row["baseline_chair_i"],
        "intervention_mean_chair_i": row["intervention_chair_i"],
        "baseline_mean_chair_s": row["baseline_chair_s"],
        "intervention_mean_chair_s": row["intervention_chair_s"],
        "n_images": row["n_images"],
        "n_fixed": row["n_fixed"],
        "n_broken": row["n_broken"],
        "n_improved": improved,
        "n_worsened": worsened,
        "target_experts": combined.get("targets") or row.get("targets", []),
        "fluency_f1_grounded": row["fluency_f1_grounded"],
    }


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha_payload = json.loads(Path(args.alpha_json).read_text())
    combined = {}
    if Path(args.combined_summary).exists():
        combined = json.loads(Path(args.combined_summary).read_text())

    results_summary = _build_results_summary(alpha_payload, combined)

    # ---- Figure 1: gate heatmap (hallucinated vs grounded) ----
    dataset_path = Path(args.probe_dir) / "probe_dataset.pt"
    if dataset_path.exists():
        data = torch.load(dataset_path, map_location="cpu", weights_only=False)
        X, y = data["X"].numpy(), data["y"].numpy()
        expected_dim = args.n_layers * args.n_experts
        if X.shape[1] != expected_dim:
            raise SystemExit(
                f"probe_dataset feature dim {X.shape[1]} != n_layers*n_experts "
                f"({args.n_layers}*{args.n_experts}={expected_dim})"
            )
        plot_gate_heatmap(
            X, y,
            n_experts=args.n_experts,
            n_layers=args.n_layers,
            title="Expert Gate Weights: Hallucinated vs Grounded Tokens "
                  "(MoE-LLaVA-StableLM-1.6B-4e)",
            output_path=str(out_dir / "gate_heatmap.pdf"),
        )

    # ---- Figure 2: probe coefficient heatmap ----
    weights_path = Path(args.probe_dir) / "probe_weights.npy"
    if weights_path.exists():
        weights = np.load(weights_path)
        plot_probe_weights(
            weights,
            n_experts=args.n_experts,
            n_layers=args.n_layers,
            output_path=str(out_dir / "probe_weights.pdf"),
        )

    # ---- Figure 3: intervention bar (baseline vs alpha=0.3) ----
    plot_intervention_bar(
        results_summary,
        output_path=str(out_dir / "intervention_bar.pdf"),
    )

    # ---- Figure 4: before/after HTML ----
    write_before_after_html(
        per_image_records=alpha_payload["per_image"],
        output_path=str(out_dir / "before_after.html"),
        results_summary=results_summary,
        title=f"Expert Suppression (alpha={results_summary['scale_factor']}): "
              "Before vs. After",
    )

    # Also emit a small sidecar JSON with the numbers used on the figures,
    # so the paper text can cite without re-reading the big alpha_0.3.json.
    sidecar = out_dir / "phase6_numbers.json"
    sidecar.write_text(json.dumps(results_summary, indent=2))
    print(f"Wrote {sidecar}")
    print(f"\nAll Phase 6 figures saved to {out_dir}")


if __name__ == "__main__":
    main()
