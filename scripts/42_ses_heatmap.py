#!/usr/bin/env python
# scripts/42_ses_heatmap.py
"""
Viz 3 — SES bootstrap-stability heatmap.

Two side-by-side heatmaps showing the bootstrap π score per (layer, expert)
cell on both MoE-LLaVA variants. SES-significant cells (π ≥ 0.95) are marked
with stars; fallback target-set cells get a black border. Layer 4 row is
highlighted to surface the cross-model finding.

Inputs:
  results/probe/stability.json
  results/phi2/probe/stability.json

Output:
  results/figures/ses_heatmap.pdf / .png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stab_stablelm", default="results/probe/stability.json")
    p.add_argument("--stab_phi2",     default="results/phi2/probe/stability.json")
    p.add_argument("--output_dir",    default="results/figures")
    return p.parse_args()


def _build_grid(stab):
    """Return (pi_matrix, has_topn dict, target_set, strict_ses, n_layers, n_experts)."""
    n_layers = stab["n_layers"]
    n_experts = stab["n_experts"]
    pi = np.zeros((n_layers, n_experts), dtype=np.float64)
    for k, v in stab["ses_pi_per_expert"].items():
        flat = int(k)
        L, E = divmod(flat, n_experts)
        pi[L, E] = v
    has_top = {int(e["flat_idx"]): e["has_score"]
               for e in stab["top_hallucination_experts"]}
    target_set = sorted(int(e["flat_idx"]) for e in stab.get("ses_significant", []))
    strict = sorted(int(e["flat_idx"]) for e in stab.get("strict_ses", []))
    return pi, has_top, target_set, strict, n_layers, n_experts


def _plot_panel(ax, stab, title, n_layers_max):
    pi, has_top, target_set, strict, nL, nE = _build_grid(stab)

    im = ax.imshow(pi, cmap="Reds", vmin=0.0, vmax=1.0, aspect="auto")

    # Annotate every cell with its π value
    for L in range(nL):
        for E in range(nE):
            v = pi[L, E]
            color = "white" if v > 0.55 else "#222"
            ax.text(E, L, f"{v:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    # Mark strict SES cells with white star (top-right corner of cell)
    for flat in strict:
        L, E = divmod(flat, nE)
        ax.text(E + 0.32, L - 0.32, "★", color="white", fontsize=14,
                ha="center", va="center", fontweight="bold")

    # Mark target_set cells (fallback) with black border
    for flat in target_set:
        L, E = divmod(flat, nE)
        ax.add_patch(Rectangle((E - 0.5, L - 0.5), 1, 1,
                               linewidth=2.5, edgecolor="#1c1c2e",
                               facecolor="none"))

    # Annotate top-3 HAS cells with HAS score (small, lower-left corner)
    top3 = sorted(has_top.items(), key=lambda kv: -kv[1])[:3]
    for flat, has in top3:
        L, E = divmod(flat, nE)
        ax.text(E - 0.32, L + 0.32, f"H={has:.2f}",
                ha="left", va="center", fontsize=7,
                color="white" if pi[L, E] > 0.55 else "#222",
                fontweight="bold", alpha=0.9)

    # Highlight layer-4 row with bold ylabel + light yellow band
    ax.axhspan(4 - 0.5, 4 + 0.5, color="#fff7c2", alpha=0.18, zorder=0)

    ax.set_xticks(range(nE))
    ax.set_xticklabels([f"E{e}" for e in range(nE)])
    ylabels = []
    for L in range(nL):
        if L == 4:
            ylabels.append(f"$\\bf{{L4}}$")
        else:
            ylabels.append(f"L{L}")
    ax.set_yticks(range(nL))
    ax.set_yticklabels(ylabels)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel("expert index", fontsize=10)
    ax.set_ylabel("MoE layer rank", fontsize=10)

    # Pad y-axis to align panel heights when n_layers differs
    if nL < n_layers_max:
        ax.set_ylim(n_layers_max - 0.5, -0.5)

    return im


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stab_s = json.load(open(args.stab_stablelm))
    stab_p = json.load(open(args.stab_phi2))
    n_layers_max = max(stab_s["n_layers"], stab_p["n_layers"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 0.45 * n_layers_max + 1.6),
        gridspec_kw={"width_ratios": [stab_s["n_experts"], stab_p["n_experts"]]},
    )

    im1 = _plot_panel(ax1, stab_s,
                      f"MoE-LLaVA-StableLM-1.6B-4e\n{stab_s['n_layers']}×{stab_s['n_experts']} = "
                      f"{stab_s['n_layers']*stab_s['n_experts']} expert cells",
                      n_layers_max)
    im2 = _plot_panel(ax2, stab_p,
                      f"MoE-LLaVA-Phi2-2.7B-4e\n{stab_p['n_layers']}×{stab_p['n_experts']} = "
                      f"{stab_p['n_layers']*stab_p['n_experts']} expert cells",
                      n_layers_max)

    cbar = fig.colorbar(im2, ax=[ax1, ax2], fraction=0.025, pad=0.04)
    cbar.set_label("bootstrap π  (top-3-frequency over 1000 resamples)", fontsize=10)

    legend_text = (
        "★ strict SES (π ≥ 0.95)   ▢ target-set cell (used in intervention)   "
        "H = HAS score (top-3 cells annotated)"
    )
    fig.suptitle(
        "Bootstrap-stability heatmap — Layer 4 carries a target-set cell in BOTH MoE-LLaVA variants",
        fontsize=13, y=1.005,
    )
    fig.text(0.5, -0.01, legend_text, ha="center", fontsize=9, color="#444")

    fig.savefig(out_dir / "ses_heatmap.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "ses_heatmap.png", dpi=200, bbox_inches="tight")
    print(f"[viz3] wrote {out_dir / 'ses_heatmap.pdf'}")
    print(f"[viz3] wrote {out_dir / 'ses_heatmap.png'}")
    print(f"[viz3] StableLM strict SES: {sorted(int(e['flat_idx']) for e in stab_s.get('strict_ses', []))}")
    print(f"[viz3] StableLM target_set: {sorted(int(e['flat_idx']) for e in stab_s.get('ses_significant', []))}")
    print(f"[viz3] Phi2 strict SES:     {sorted(int(e['flat_idx']) for e in stab_p.get('strict_ses', []))}")
    print(f"[viz3] Phi2 target_set:     {sorted(int(e['flat_idx']) for e in stab_p.get('ses_significant', []))}")


if __name__ == "__main__":
    main()
