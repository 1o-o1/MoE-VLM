#!/usr/bin/env python
# scripts/24_two_model_results_figure.py
"""
Two-model side-by-side bar chart for the results slide.

Left panel:  CHAIR-i (lower = better) baseline vs α=0.3 for StableLM and Phi2.
Right panel: MME existence subscore /200 (higher = better) baseline vs α=0.3.

Reads:
  results/alpha_sweep/summary.json            (StableLM α-sweep, α=0.3 row)
  results/phi2/alpha_sweep/summary.json       (Phi2 cross-model)
  results/mme/{baseline,alpha_0.3}.json       (StableLM MME)
  results/phi2/mme/{baseline,alpha_0.3}.json  (Phi2 MME)

Writes:
  results/figures/two_model_results.pdf / .png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _alpha_row(path):
    s = json.load(open(path))
    for r in s["rows"]:
        if abs(r.get("alpha", -1) - 0.3) < 1e-6:
            return r
    return s["rows"][0]


def main():
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    s_row = _alpha_row("results/alpha_sweep/summary.json")
    p_row = _alpha_row("results/phi2/alpha_sweep/summary.json")

    s_mme_b = json.load(open("results/mme/baseline.json"))["summary"]
    s_mme_a = json.load(open("results/mme/alpha_0.3.json"))["summary"]
    p_mme_b = json.load(open("results/phi2/mme/baseline.json"))["summary"]
    p_mme_a = json.load(open("results/phi2/mme/alpha_0.3.json"))["summary"]

    chair_data = {
        "StableLM-1.6B-4e": (s_row["baseline_chair_i"] * 100,
                             s_row["intervention_chair_i"] * 100),
        "Phi2-2.7B-4e":     (p_row["baseline_chair_i"] * 100,
                             p_row["intervention_chair_i"] * 100),
    }
    mme_data = {
        "StableLM-1.6B-4e": (s_mme_b["subtasks"]["existence"]["subscore_out_of_200"],
                             s_mme_a["subtasks"]["existence"]["subscore_out_of_200"]),
        "Phi2-2.7B-4e":     (p_mme_b["subtasks"]["existence"]["subscore_out_of_200"],
                             p_mme_a["subtasks"]["existence"]["subscore_out_of_200"]),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    bw = 0.34

    # --- LEFT: CHAIR-i ---
    models = list(chair_data.keys())
    x = np.arange(len(models))
    base_vals = [chair_data[m][0] for m in models]
    int_vals  = [chair_data[m][1] for m in models]

    b1 = ax1.bar(x - bw/2, base_vals, bw, color="#7f8c8d",
                 edgecolor="black", label="baseline")
    b2 = ax1.bar(x + bw/2, int_vals, bw, color="#27ae60",
                 edgecolor="black", label="α = 0.3 intervention")

    for xi, m in enumerate(models):
        b, a = chair_data[m]
        rel = (a - b) / b * 100.0
        ax1.text(xi - bw/2, b + 0.15, f"{b:.2f}%", ha="center",
                 fontsize=10, fontweight="bold")
        ax1.text(xi + bw/2, a + 0.15, f"{a:.2f}%", ha="center",
                 fontsize=10, fontweight="bold", color="#27ae60")
        ax1.annotate(f"{rel:+.1f}%", xy=(xi, max(b, a) + 1.0),
                     ha="center", fontsize=12, fontweight="bold",
                     color="#27ae60" if rel < 0 else "#c0392b")

    ax1.set_xticks(x); ax1.set_xticklabels(models, fontsize=11)
    ax1.set_ylabel("CHAIR-i (%)   — lower is better", fontsize=11)
    ax1.set_title("Object hallucination (COCO val2014, 500 imgs)",
                  fontsize=12, pad=10)
    ax1.set_ylim(0, max(max(base_vals), max(int_vals)) + 3)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- RIGHT: MME existence ---
    base_vals_mme = [mme_data[m][0] for m in models]
    int_vals_mme  = [mme_data[m][1] for m in models]

    ax2.bar(x - bw/2, base_vals_mme, bw, color="#7f8c8d",
            edgecolor="black", label="baseline")
    ax2.bar(x + bw/2, int_vals_mme, bw, color="#3498db",
            edgecolor="black", label="α = 0.3 intervention")

    for xi, m in enumerate(models):
        b, a = mme_data[m]
        delta = a - b
        ax2.text(xi - bw/2, b + 1.5, f"{b:.0f}", ha="center",
                 fontsize=10, fontweight="bold")
        ax2.text(xi + bw/2, a + 1.5, f"{a:.0f}", ha="center",
                 fontsize=10, fontweight="bold", color="#2980b9")
        ax2.annotate(f"{delta:+.0f}", xy=(xi, max(b, a) + 7),
                     ha="center", fontsize=12, fontweight="bold",
                     color="#27ae60" if delta > 0 else
                           ("#7f8c8d" if delta == 0 else "#c0392b"))

    ax2.set_xticks(x); ax2.set_xticklabels(models, fontsize=11)
    ax2.set_ylabel("MME existence subscore  /200  — higher is better", fontsize=11)
    ax2.set_title("MME-Hallucination existence subtask (240 Q×A)",
                  fontsize=12, pad=10)
    ax2.set_ylim(0, 220)
    ax2.legend(loc="lower right", fontsize=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Soft α-scale intervention generalises across "
                 "MoE-LLaVA model sizes",
                 fontsize=13, y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "two_model_results.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "two_model_results.png", dpi=200, bbox_inches="tight")
    print(f"Wrote {out_dir/'two_model_results.pdf'}")
    print(f"Wrote {out_dir/'two_model_results.png'}")


if __name__ == "__main__":
    main()
