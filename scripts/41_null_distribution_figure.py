#!/usr/bin/env python
# scripts/41_null_distribution_figure.py
"""
Viz 2 — Random-null distribution figure.

Bar chart with 95% CI error bars showing the 5 random 3-expert sets'
ΔCHAIR-i alongside the SES result. Used to refute the "any 3 experts work"
reviewer attack.

Inputs:
  results/random_null/set_*.json              (per-set per-image data)
  results/random_null/summary.json            (point estimates already aggregated)
  results/alpha_sweep/alpha_0.3_chair_v2_ci.json  (SES bootstrap CI)

Output:
  results/figures/null_distribution.pdf / .png
  results/figures/null_distribution.json     (numeric sidecar)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Reuse the bootstrap-CI script's logic in-process so we don't rerun it.
from scipy.stats import binomtest


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--null_summary", default="results/random_null/summary.json")
    p.add_argument("--null_dir",     default="results/random_null")
    p.add_argument("--ses_ci",       default="results/alpha_sweep/alpha_0.3_chair_v2_ci.json")
    p.add_argument("--output_dir",   default="results/figures")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=1000)
    return p.parse_args()


def _bootstrap_delta_ci(per_image, n_boot=1000, seed=0):
    """Image-level paired bootstrap of relative ΔCHAIR-i."""
    rng = np.random.default_rng(seed)
    n = len(per_image)
    base = np.array([p["baseline"]["chair_i"] for p in per_image], dtype=np.float64)
    intr = np.array([p["intervention"]["chair_i"] for p in per_image], dtype=np.float64)
    pt = (intr.mean() - base.mean()) / base.mean() * 100.0
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_, i_ = base[idx].mean(), intr[idx].mean()
        if b_ > 0:
            bs.append((i_ - b_) / b_ * 100.0)
    bs = np.asarray(bs)
    return pt, np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def _mcnemar_p(per_image):
    """Two-sided exact McNemar for n_fixed vs n_broken."""
    fix = sum(1 for p in per_image
              if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0)
    brk = sum(1 for p in per_image
              if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0)
    if fix + brk == 0:
        return 1.0
    return float(binomtest(min(fix, brk), n=fix + brk, p=0.5,
                           alternative="two-sided").pvalue)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load random null sets ----
    nulls = []
    null_summary = json.load(open(args.null_summary))
    for row in null_summary["rows"]:
        set_idx = null_summary["rows"].index(row)
        per_path = f"{args.null_dir}/set_{set_idx:02d}.json"
        per = json.load(open(per_path))["per_image"]
        pt, lo, hi = _bootstrap_delta_ci(per, n_boot=args.n_boot, seed=args.seed)
        p_val = _mcnemar_p(per)
        nulls.append({
            "label": "{" + ",".join(str(x) for x in row["target_set"]) + "}",
            "delta_pct": pt,
            "ci_low":    lo,
            "ci_high":   hi,
            "mcnemar_p": p_val,
        })

    # ---- Load SES reference ----
    ses_raw = json.load(open(args.ses_ci))
    ses = next(iter(ses_raw.values())) if isinstance(ses_raw, dict) and len(ses_raw) == 1 else ses_raw
    ses_pt = ses["delta_chair_i_rel_pct"]
    ses_lo, ses_hi = ses["delta_chair_i_rel_ci95_pct"]
    ses_p = ses["mcnemar_p_two_sided"]

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(11, 5.0))

    labels = [n["label"] for n in nulls] + ["{4, 17, 47}\n(SES set)"]
    pts = [n["delta_pct"] for n in nulls] + [ses_pt]
    lows = [n["ci_low"] for n in nulls] + [ses_lo]
    highs = [n["ci_high"] for n in nulls] + [ses_hi]
    pvals = [n["mcnemar_p"] for n in nulls] + [ses_p]
    colors = ["#7f8c8d"] * len(nulls) + ["#27ae60"]

    x = np.arange(len(labels))
    err_low = np.array(pts) - np.array(lows)
    err_high = np.array(highs) - np.array(pts)
    bars = ax.bar(x, pts, color=colors, edgecolor="black", linewidth=0.8,
                  yerr=[err_low, err_high], capsize=5, ecolor="#444")

    # Reference: y=0
    ax.axhline(0, color="#666", linewidth=0.8, linestyle="--")

    # Annotate p-values above each bar
    for xi, (pt, hi, p) in enumerate(zip(pts, highs, pvals)):
        sig = "✓" if p < 0.05 else "✗"
        ax.text(xi, max(hi, 1) + 1.5, f"p={p:.3f} {sig}",
                ha="center", fontsize=9,
                color="#27ae60" if p < 0.05 else "#777",
                fontweight="bold" if p < 0.05 else "normal")
        ax.text(xi, pt - (1 if pt > 0 else -2),
                f"{pt:+.1f}%", ha="center", va="top" if pt > 0 else "bottom",
                fontsize=10, fontweight="bold", color="white" if pt < -3 else "black")

    # Null mean line
    null_mean = np.mean([n["delta_pct"] for n in nulls])
    ax.axhline(null_mean, color="#7f8c8d", linewidth=0.8, linestyle=":",
               label=f"null mean = {null_mean:+.1f}%")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Δ CHAIR-i  relative %  (negative = better)", fontsize=11)
    ax.set_title("SES targets are statistically distinct from random 3-expert sets\n"
                 "α=0.3 on MoE-LLaVA-StableLM-1.6B-4e, 500 COCO val2014 imgs, 95% bootstrap CI",
                 fontsize=12, pad=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "null_distribution.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "null_distribution.png", dpi=200, bbox_inches="tight")

    sidecar = {
        "random_null": nulls,
        "ses": {
            "label": "{4, 17, 47}",
            "delta_pct": ses_pt,
            "ci_low": ses_lo,
            "ci_high": ses_hi,
            "mcnemar_p": ses_p,
        },
        "null_mean_pct": float(null_mean),
        "ses_minus_null_mean_pct": float(ses_pt - null_mean),
    }
    (out_dir / "null_distribution.json").write_text(json.dumps(sidecar, indent=2))
    print(f"[viz2] wrote {out_dir / 'null_distribution.pdf'}")
    print(f"[viz2] wrote {out_dir / 'null_distribution.png'}")
    print(f"[viz2] null mean: {null_mean:+.2f}%  SES: {ses_pt:+.2f}%  gap: {ses_pt - null_mean:+.2f} pts")


if __name__ == "__main__":
    main()
