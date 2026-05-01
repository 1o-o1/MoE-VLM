#!/usr/bin/env python
# scripts/21_primitive_target_grid.py
"""
2×4 primitive × target heatmap figure for the CVPR submission.

Rows:    {hard −∞ mask, soft α=0.3 scale}
Columns: {target {4}, target {17}, target {47}, full {4, 17, 47}}
Values:  ΔCHAIR-i relative to within-row baseline (so each cell uses its OWN
         500-image baseline — see § 6.6 baseline-drift note in AUDIT).

Reads:
  results/mask_sweep/summary.json           (hard primitive, all four columns)
  results/alpha_single_t{4,17,47}/summary.json  (soft singletons)
  results/alpha_sweep/summary.json          (soft full triple, alpha=0.3 row)

Writes:
  results/figures/primitive_target_grid.pdf / .png
  results/figures/primitive_target_grid.json  (numeric sidecar)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mask_summary", default="results/mask_sweep/summary.json")
    p.add_argument("--alpha_full_summary", default="results/alpha_sweep/summary.json")
    p.add_argument("--alpha_t4_summary", default="results/alpha_single_t4/summary.json")
    p.add_argument("--alpha_t17_summary", default="results/alpha_single_t17/summary.json")
    p.add_argument("--alpha_t47_summary", default="results/alpha_single_t47/summary.json")
    p.add_argument("--output_dir", default="results/figures")
    return p.parse_args()


def _rel_delta(intervention, baseline):
    if baseline == 0:
        return 0.0
    return (intervention - baseline) / baseline * 100.0


def _hard_row(mask_summary):
    rows = mask_summary["rows"]
    by_mask = {tuple(sorted(r["mask"])): r for r in rows}
    out = {}
    out["{4}"]    = _rel_delta(by_mask[(4,)]["intervention_chair_i"],   by_mask[(4,)]["baseline_chair_i"])
    out["{17}"]   = _rel_delta(by_mask[(17,)]["intervention_chair_i"],  by_mask[(17,)]["baseline_chair_i"])
    out["{47}"]   = _rel_delta(by_mask[(47,)]["intervention_chair_i"], by_mask[(47,)]["baseline_chair_i"])
    triple_key = tuple(sorted([4, 17, 47]))
    out["{4,17,47}"] = _rel_delta(by_mask[triple_key]["intervention_chair_i"],
                                  by_mask[triple_key]["baseline_chair_i"])
    out["_baselines"] = {
        "{4}":    by_mask[(4,)]["baseline_chair_i"],
        "{17}":   by_mask[(17,)]["baseline_chair_i"],
        "{47}":   by_mask[(47,)]["baseline_chair_i"],
        "{4,17,47}": by_mask[triple_key]["baseline_chair_i"],
    }
    out["_interventions"] = {
        "{4}":    by_mask[(4,)]["intervention_chair_i"],
        "{17}":   by_mask[(17,)]["intervention_chair_i"],
        "{47}":   by_mask[(47,)]["intervention_chair_i"],
        "{4,17,47}": by_mask[triple_key]["intervention_chair_i"],
    }
    return out


def _soft_row(t4_sum, t17_sum, t47_sum, full_sum):
    def _row03(s):
        for r in s["rows"]:
            if abs(r.get("alpha", -1) - 0.3) < 1e-6:
                return r
        return s["rows"][0]
    r4  = _row03(t4_sum)
    r17 = _row03(t17_sum)
    r47 = _row03(t47_sum)
    r_full = _row03(full_sum)
    out = {
        "{4}":  _rel_delta(r4["intervention_chair_i"],  r4["baseline_chair_i"]),
        "{17}": _rel_delta(r17["intervention_chair_i"], r17["baseline_chair_i"]),
        "{47}": _rel_delta(r47["intervention_chair_i"], r47["baseline_chair_i"]),
        "{4,17,47}": _rel_delta(r_full["intervention_chair_i"], r_full["baseline_chair_i"]),
    }
    out["_baselines"] = {
        "{4}":  r4["baseline_chair_i"],
        "{17}": r17["baseline_chair_i"],
        "{47}": r47["baseline_chair_i"],
        "{4,17,47}": r_full["baseline_chair_i"],
    }
    out["_interventions"] = {
        "{4}":  r4["intervention_chair_i"],
        "{17}": r17["intervention_chair_i"],
        "{47}": r47["intervention_chair_i"],
        "{4,17,47}": r_full["intervention_chair_i"],
    }
    return out


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = json.loads(Path(args.mask_summary).read_text())
    alpha_full = json.loads(Path(args.alpha_full_summary).read_text())
    t4  = json.loads(Path(args.alpha_t4_summary).read_text())
    t17 = json.loads(Path(args.alpha_t17_summary).read_text())
    t47 = json.loads(Path(args.alpha_t47_summary).read_text())

    hard = _hard_row(mask)
    soft = _soft_row(t4, t17, t47, alpha_full)

    cols = ["{4}", "{17}", "{47}", "{4,17,47}"]
    col_labels = ["{4}\nL1·E0\nscene", "{17}\nL4·E1\nscaffold",
                  "{47}\nL11·E3\nterminal NP", "{4, 17, 47}\nfull SES set"]
    row_labels = ["hard −∞\nmask (SAFEx)", "soft α=0.3\nscale (ours)"]
    M = np.array([[hard[c] for c in cols],
                  [soft[c] for c in cols]])

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    vmax = max(abs(M).max(), 1.0)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(2))
    ax.set_yticklabels(row_labels, fontsize=11)
    ax.set_xlabel("target SES expert set", fontsize=11)

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            color = "white" if abs(v) > 0.6 * vmax else "black"
            ax.text(j, i, f"{v:+.1f}%", ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("ΔCHAIR-i  (% relative to within-row baseline; negative = better)",
                   fontsize=10)
    ax.set_title("Primitive × Target ΔCHAIR-i — soft α-scale vs SAFEx hard mask\n"
                 "MoE-LLaVA-StableLM-1.6B-4e, COCO val2014 500 imgs",
                 fontsize=12, pad=8)
    fig.tight_layout()
    fig.savefig(out_dir / "primitive_target_grid.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "primitive_target_grid.png", dpi=200, bbox_inches="tight")

    sidecar = {
        "rows": ["hard_inf_mask", "soft_alpha_0.3"],
        "cols": cols,
        "delta_chair_i_rel_pct": M.tolist(),
        "hard": hard,
        "soft": soft,
    }
    (out_dir / "primitive_target_grid.json").write_text(json.dumps(sidecar, indent=2))
    print(f"Wrote {out_dir/'primitive_target_grid.pdf'}")
    print(f"Wrote {out_dir/'primitive_target_grid.png'}")
    print(f"Wrote {out_dir/'primitive_target_grid.json'}")
    print()
    print(f"{'':<24}" + "".join(f"{c:>14}" for c in cols))
    for ri, rl in enumerate(["hard −∞ mask", "soft α=0.3"]):
        print(f"{rl:<24}" + "".join(f"{M[ri, ci]:>13.1f}%" for ci, _ in enumerate(cols)))


if __name__ == "__main__":
    main()
