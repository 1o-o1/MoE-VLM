#!/usr/bin/env python
# scripts/15_mask_visualize.py
"""
Post-mask-sweep figure: a grouped bar chart comparing baseline vs each mask set
(single-target ablations and the full mask) on CHAIR-i and fluency F1.

Reads:
  - results/mask_sweep/summary.json  (produced by scripts/11_mask_sweep.py)
  - optionally results/alpha_sweep/summary.json for a reference α=0.3 row

Writes:
  - results/figures/mask_bar.pdf / .png
  - results/figures/mask_numbers.json  (sidecar with the numbers)

Designed to plug straight into Section 4.3 (intervention efficacy).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _pretty_tag(tag: str, flat_to_label: dict[int, str]) -> str:
    if tag == "baseline":
        return "baseline"
    flats = [int(x) for x in tag.split("_") if x]
    parts = [flat_to_label.get(f, f"flat={f}") for f in flats]
    return "  +  ".join(parts)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mask_summary", required=True,
                   help="results/mask_sweep/summary.json")
    p.add_argument("--labels_json", required=True,
                   help="results/analysis/expert_labels.json (for pretty names)")
    p.add_argument("--alpha_summary", default=None,
                   help="optional results/alpha_sweep/summary.json for α=0.3 row")
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(Path(args.mask_summary).read_text())
    labels = json.loads(Path(args.labels_json).read_text())
    flat_to_label = {
        r["flat_idx"]: f"L{r['moe_layer_rank']}·E{r['expert_idx']}"
        for r in labels["all_experts"]
    }
    rows = summary["rows"]

    # Optional α-sweep reference row
    alpha_ref = None
    if args.alpha_summary and Path(args.alpha_summary).exists():
        asum = json.loads(Path(args.alpha_summary).read_text())
        # Pick the α=0.3 row if present, otherwise smallest alpha.
        cand = [r for r in asum.get("rows", []) if abs(r.get("alpha", -1) - 0.3) < 1e-6]
        if not cand:
            cand = sorted(asum.get("rows", []), key=lambda r: r.get("alpha", 1.0))
        if cand:
            alpha_ref = cand[0]

    # Build display rows in a stable order: baseline, singles, full, α-ref.
    ordered = []
    baselines = [r for r in rows if not r["mask"]]
    singles = sorted([r for r in rows if len(r["mask"]) == 1],
                     key=lambda r: r["mask"][0])
    multis = [r for r in rows if len(r["mask"]) >= 2]

    if baselines:
        ordered.append(baselines[0])
    ordered.extend(singles)
    ordered.extend(multis)

    tags = [_pretty_tag(r["mask_tag"], flat_to_label) for r in ordered]
    chair_i = [r["intervention_chair_i"] for r in ordered]
    chair_s = [r["intervention_chair_s"] for r in ordered]
    fluency = [r["fluency_f1_grounded"] for r in ordered]
    n_fixed = [r["n_fixed"] for r in ordered]
    n_broken = [r["n_broken"] for r in ordered]

    if alpha_ref is not None:
        tgts = alpha_ref.get("targets") or alpha_ref.get("target_experts", [])
        tags.append(f"α=0.3 (soft)\n{'+'.join(str(t) for t in tgts)}")
        chair_i.append(alpha_ref.get("intervention_chair_i",
                                     alpha_ref.get("intervention_mean_chair_i", float("nan"))))
        chair_s.append(alpha_ref.get("intervention_chair_s",
                                     alpha_ref.get("intervention_mean_chair_s", float("nan"))))
        fluency.append(alpha_ref.get("fluency_f1_grounded", float("nan")))
        n_fixed.append(alpha_ref.get("n_fixed", 0))
        n_broken.append(alpha_ref.get("n_broken", 0))

    x = np.arange(len(tags))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8),
                                   gridspec_kw={"width_ratios": [1.6, 1]})

    # Left panel: CHAIR-i bars with baseline dashed reference.
    baseline_ci = ordered[0]["baseline_chair_i"] if ordered else 0.0
    colors = ["#c0c0c0"] + ["#3498db"] * (len(singles)) + ["#e74c3c"] * (len(multis))
    if alpha_ref is not None:
        colors.append("#2ecc71")
    bars = ax1.bar(x, chair_i, color=colors, edgecolor="black", linewidth=0.6)
    ax1.axhline(baseline_ci, color="black", linestyle="--", linewidth=0.8,
                label=f"baseline CHAIR-i = {baseline_ci:.4f}")
    for xi, (ci, nf, nb) in enumerate(zip(chair_i, n_fixed, n_broken)):
        ax1.text(xi, ci + 0.001, f"{ci:.4f}\n+{nf}/-{nb}",
                 ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tags, rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("mean CHAIR-i  (lower = less hallucination)")
    ax1.set_title("SAFEx-style hard mask — per-target ablation sweep")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: fluency F1 on grounded subset.
    ax2.bar(x, fluency, color=colors, edgecolor="black", linewidth=0.6)
    ax2.axhline(1.0, color="grey", linestyle=":", linewidth=0.8)
    for xi, f in enumerate(fluency):
        ax2.text(xi, f + 0.004, f"{f:.3f}",
                 ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tags, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("fluency F1 (grounded subset)")
    ax2.set_ylim(0.9, 1.02)
    ax2.set_title("Fluency preservation")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Mask-sweep: single-expert ablations vs. full SAFEx mask", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "mask_bar.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "mask_bar.png", dpi=200, bbox_inches="tight")

    sidecar = {
        "rows": [
            {
                "mask_tag": r["mask_tag"],
                "mask": r["mask"],
                "baseline_chair_i": r["baseline_chair_i"],
                "intervention_chair_i": r["intervention_chair_i"],
                "baseline_chair_s": r["baseline_chair_s"],
                "intervention_chair_s": r["intervention_chair_s"],
                "fluency_f1_grounded": r["fluency_f1_grounded"],
                "n_fixed": r["n_fixed"],
                "n_broken": r["n_broken"],
                "pretty_label": _pretty_tag(r["mask_tag"], flat_to_label),
            }
            for r in rows
        ],
        "alpha_reference": alpha_ref,
    }
    (out_dir / "mask_numbers.json").write_text(json.dumps(sidecar, indent=2))
    print(f"Wrote {out_dir/'mask_bar.pdf'}")
    print(f"Wrote {out_dir/'mask_bar.png'}")
    print(f"Wrote {out_dir/'mask_numbers.json'}")


if __name__ == "__main__":
    main()
