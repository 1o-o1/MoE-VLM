#!/usr/bin/env python
# scripts/14_dossier_figure.py
"""
Figure 4 builder: per-SES-target horizontal bar chart of top-K routed tokens.

One panel per SES-significant expert (L1*E0, L4*E1, L11*E3). Each panel shows
top-K tokens as horizontal bars coloured by POS (NOUN/PROPN, ADJ, VERB, ADP/DET
scaffold, other). This turns the expert_labels.json dossier into the visual
payoff that sits next to the mask-sweep table in Section 4.

Output: results/figures/expert_dossier.pdf (and .png for the slide deck).
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


POS_COLORS = {
    "NOUN": "#1f77b4",      # blue
    "PROPN": "#1f77b4",     # blue (collapse with NOUN)
    "ADJ": "#2ca02c",       # green
    "VERB": "#d62728",      # red
    "ADV": "#ff7f0e",       # orange
    "ADP": "#9467bd",       # purple  (scaffold)
    "DET": "#9467bd",       # purple  (scaffold)
    "PRON": "#9467bd",      # purple  (scaffold)
    "CCONJ": "#9467bd",     # purple  (scaffold)
    "PART": "#9467bd",
    "AUX": "#9467bd",
    "X": "#7f7f7f",         # grey
}


def _pos_for_token_with_nltk(token: str) -> str:
    try:
        import nltk
        tag = nltk.pos_tag([token])[0][1]
        return {
            "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
            "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
            "VBP": "VERB", "VBZ": "VERB",
            "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
            "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
            "DT": "DET", "PDT": "DET", "WDT": "DET",
            "IN": "ADP", "TO": "ADP",
            "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
            "CC": "CCONJ",
        }.get(tag, "X")
    except Exception:
        return "X"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels_json", required=True,
                   help="results/analysis/expert_labels.json")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--top_k", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(Path(args.labels_json).read_text())
    dossier = data["dossier"]
    if not dossier:
        raise RuntimeError("no dossier rows in expert_labels.json")

    n = len(dossier)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.8), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, row in zip(axes, dossier):
        top = row["top_tokens"][:args.top_k]
        tokens = [t["token"] for t in top][::-1]  # reverse so largest is on top
        weights = [t["weight"] for t in top][::-1]
        poss = [_pos_for_token_with_nltk(t) for t in tokens]
        colors = [POS_COLORS.get(p, "#7f7f7f") for p in poss]

        y = np.arange(len(tokens))
        ax.barh(y, weights, color=colors, edgecolor="black", linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(tokens, fontsize=10)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("max routed gate weight")
        ax.axvline(0.5, color="grey", linestyle=":", linewidth=0.8)
        ax.set_title(
            f"L{row['moe_layer_rank']}*E{row['expert_idx']}   "
            f"flat={row['flat_idx']}\n"
            f"{row['functional_label']} "
            f"(COCO-hit={row['coco_hit_rate']:.0%})",
            fontsize=11,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Shared legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=POS_COLORS["NOUN"], label="NOUN/PROPN"),
        plt.Rectangle((0, 0), 1, 1, color=POS_COLORS["ADJ"], label="ADJ"),
        plt.Rectangle((0, 0), 1, 1, color=POS_COLORS["VERB"], label="VERB"),
        plt.Rectangle((0, 0), 1, 1, color=POS_COLORS["ADP"], label="ADP/DET/PRON/CCONJ (scaffold)"),
        plt.Rectangle((0, 0), 1, 1, color=POS_COLORS["X"], label="other"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=9)

    fig.suptitle("Functional roles of SES-significant experts", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "expert_dossier.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "expert_dossier.png", dpi=200, bbox_inches="tight")
    print(f"Wrote {out_dir/'expert_dossier.pdf'}")
    print(f"Wrote {out_dir/'expert_dossier.png'}")


if __name__ == "__main__":
    main()
