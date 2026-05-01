#!/usr/bin/env python
# scripts/07_visualize.py
"""
Produce all figures for the paper.
Usage: python scripts/07_visualize.py \
    --probe_dir results/probe \
    --intervention_json results/intervention/intervention_results.json \
    --output_dir results/figures \
    --n_experts 8 \
    --n_layers 32
"""
import argparse
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.viz.routing_heatmap import plot_gate_heatmap
from src.viz.caption_highlight import write_before_after_html


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--intervention_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_experts", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=32)
    return p.parse_args()


def plot_intervention_bar(results: dict, output_path: str) -> None:
    """Bar chart comparing baseline vs intervention CHAIRi."""
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Baseline", f"Intervention\n(scale={results['scale_factor']})"]
    values = [results["baseline_mean_chair_i"], results["intervention_mean_chair_i"]]
    colors = ["#e74c3c", "#2ecc71"]
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="black")
    ax.set_ylabel("Mean CHAIRi")
    ax.set_title(f"Hallucination Rate: Baseline vs Expert Logit Scaling\n(n={results['n_images']} images)")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    delta = (results["baseline_mean_chair_i"] - results["intervention_mean_chair_i"])
    rel_delta = delta / max(1e-9, results["baseline_mean_chair_i"]) * 100
    ax.text(0.5, 0.95, f"Δ = {delta:.4f} ({rel_delta:.1f}% reduction)",
            ha="center", va="top", transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved intervention bar chart to {output_path}")


def plot_probe_weights(weights: np.ndarray, n_experts: int, n_layers: int, output_path: str) -> None:
    """Heatmap of probe coefficients reshaped to (n_layers, n_experts)."""
    w = weights.reshape(n_layers, n_experts)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        w, ax=ax,
        cmap="RdBu_r",
        center=0,
        xticklabels=[f"E{i}" for i in range(n_experts)],
        yticklabels=[f"L{i}" for i in range(n_layers)],
        annot=n_experts <= 8,
        fmt=".2f",
    )
    ax.set_title("Linear Probe Coefficients\n(positive = hallucination-associated)")
    ax.set_xlabel("Expert Index")
    ax.set_ylabel("Layer")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved probe weights heatmap to {output_path}")


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Figure 1: Gate weight heatmap (hallucinated vs grounded)
    dataset_path = Path(args.probe_dir) / "probe_dataset.pt"
    if dataset_path.exists():
        data = torch.load(dataset_path, map_location="cpu")
        X, y = data["X"].numpy(), data["y"].numpy()
        plot_gate_heatmap(
            X, y,
            n_experts=args.n_experts,
            n_layers=args.n_layers,
            title="Expert Gate Weights: Hallucinated vs Grounded Tokens",
            output_path=str(Path(args.output_dir) / "gate_heatmap.pdf"),
        )

    # Figure 2: Probe coefficient heatmap
    weights_path = Path(args.probe_dir) / "probe_weights.npy"
    if weights_path.exists():
        weights = np.load(weights_path)
        plot_probe_weights(
            weights,
            n_experts=args.n_experts,
            n_layers=args.n_layers,
            output_path=str(Path(args.output_dir) / "probe_weights.pdf"),
        )

    # Figure 3: Intervention bar chart
    if Path(args.intervention_json).exists():
        with open(args.intervention_json) as f:
            intervention = json.load(f)
        plot_intervention_bar(
            intervention,
            output_path=str(Path(args.output_dir) / "intervention_bar.pdf"),
        )

        # Figure 4: Before/after HTML (if per-image records exist)
        per_image_path = Path(args.intervention_json).parent / "per_image_records.json"
        if per_image_path.exists():
            with open(per_image_path) as f:
                per_image = json.load(f)
            write_before_after_html(
                per_image_records=per_image,
                output_path=str(Path(args.output_dir) / "before_after.html"),
                results_summary=intervention,
                title="Expert Suppression: Before vs. After",
            )

    print(f"\nAll figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
