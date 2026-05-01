#!/usr/bin/env python
# scripts/29_bootstrap_ci.py
"""
Image-level bootstrap confidence intervals for headline intervention numbers.

Why: with 500 images and ~109 hallucinated tokens, point estimates of
ΔCHAIR-i, n_fixed, and n_broken are fragile. Codex's feedback.md P0 #6
asks for 95% bootstrap CIs on the headline numbers. This script consumes
any per-image JSON produced by `08_alpha_sweep.py`, `11_mask_sweep.py`,
`27_logit_shift_eval.py`, the `recompute_chair_from_cached.py` _v2 files,
or the in-development `28_random_target_null.py` and `31_probe_conditional_eval.py`,
and reports CIs.

Bootstrap protocol: B=1000 image-level resamples (with replacement). For each
resample, recompute the per-image-mean of (intervention_chair_i − baseline_chair_i)
and ΔCHAIR-i relative %. CIs are 2.5%/97.5% percentiles. McNemar's test
(exact for low counts) compares paired n_fixed vs n_broken across the original
500 images.

Usage:
  python scripts/29_bootstrap_ci.py --input results/alpha_sweep/alpha_0.3_chair_v2.json
  python scripts/29_bootstrap_ci.py --batch-glob 'results/{alpha_sweep,mask_sweep,logit_shift}/*_chair_v2.json' \
                                   --output results/probe/bootstrap_cis.json

Outputs (single-input mode): prints the table and writes a sidecar JSON next
to the input. Outputs (batch mode): one consolidated `bootstrap_cis.json`.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None,
                   help="Single per-image JSON. Mutually exclusive with --batch-glob.")
    p.add_argument("--batch-glob", default=None,
                   help="Glob pattern to process many JSONs at once.")
    p.add_argument("--output", default=None,
                   help="Where to save the consolidated CIs. In single mode "
                        "defaults to <input>_ci.json.")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _per_image_arrays(per_image: list[dict]) -> dict[str, np.ndarray]:
    """Pack per-image quantities into numpy arrays for bootstrap."""
    n = len(per_image)
    arr_b_ci = np.zeros(n, dtype=np.float64)
    arr_i_ci = np.zeros(n, dtype=np.float64)
    arr_b_cs = np.zeros(n, dtype=np.float64)
    arr_i_cs = np.zeros(n, dtype=np.float64)
    fixed = np.zeros(n, dtype=np.int8)
    broken = np.zeros(n, dtype=np.int8)
    for i, p in enumerate(per_image):
        b = p.get("baseline", {})
        I = p.get("intervention", {})
        bci = float(b.get("chair_i", 0.0))
        ici = float(I.get("chair_i", 0.0))
        bcs = float(b.get("chair_s", 0.0))
        ics = float(I.get("chair_s", 0.0))
        arr_b_ci[i] = bci
        arr_i_ci[i] = ici
        arr_b_cs[i] = bcs
        arr_i_cs[i] = ics
        # Fixed = baseline had a hallucination, intervention removed all
        if bci > 0 and ici == 0:
            fixed[i] = 1
        # Broken = baseline was clean, intervention introduced a hallucination
        if bci == 0 and ici > 0:
            broken[i] = 1
    return {
        "b_ci": arr_b_ci, "i_ci": arr_i_ci,
        "b_cs": arr_b_cs, "i_cs": arr_i_cs,
        "fixed": fixed, "broken": broken,
    }


def _bootstrap_metrics(arrs: dict, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(arrs["b_ci"])

    # Original-sample point estimates
    base_ci = arrs["b_ci"].mean()
    int_ci = arrs["i_ci"].mean()
    delta_ci_abs = int_ci - base_ci
    delta_ci_rel = (int_ci - base_ci) / base_ci * 100.0 if base_ci > 0 else 0.0

    base_cs = arrs["b_cs"].mean()
    int_cs = arrs["i_cs"].mean()
    delta_cs_abs = int_cs - base_cs
    delta_cs_rel = (int_cs - base_cs) / base_cs * 100.0 if base_cs > 0 else 0.0

    n_fixed = int(arrs["fixed"].sum())
    n_broken = int(arrs["broken"].sum())

    # Bootstrap distributions
    boot_delta_ci_abs = np.zeros(n_boot)
    boot_delta_ci_rel = np.zeros(n_boot)
    boot_delta_cs_abs = np.zeros(n_boot)
    boot_n_fixed = np.zeros(n_boot, dtype=np.int32)
    boot_n_broken = np.zeros(n_boot, dtype=np.int32)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b_ci = arrs["b_ci"][idx].mean()
        i_ci = arrs["i_ci"][idx].mean()
        boot_delta_ci_abs[b] = i_ci - b_ci
        boot_delta_ci_rel[b] = (i_ci - b_ci) / b_ci * 100.0 if b_ci > 0 else 0.0
        b_cs = arrs["b_cs"][idx].mean()
        i_cs = arrs["i_cs"][idx].mean()
        boot_delta_cs_abs[b] = i_cs - b_cs
        boot_n_fixed[b] = arrs["fixed"][idx].sum()
        boot_n_broken[b] = arrs["broken"][idx].sum()

    def ci(a, lo=2.5, hi=97.5):
        return float(np.percentile(a, lo)), float(np.percentile(a, hi))

    return {
        "n_images": n,
        # CHAIR-i
        "baseline_chair_i": float(base_ci),
        "intervention_chair_i": float(int_ci),
        "delta_chair_i_abs": float(delta_ci_abs),
        "delta_chair_i_abs_ci95": list(ci(boot_delta_ci_abs)),
        "delta_chair_i_rel_pct": float(delta_ci_rel),
        "delta_chair_i_rel_ci95_pct": list(ci(boot_delta_ci_rel)),
        # CHAIR-s
        "baseline_chair_s": float(base_cs),
        "intervention_chair_s": float(int_cs),
        "delta_chair_s_abs": float(delta_cs_abs),
        "delta_chair_s_abs_ci95": list(ci(boot_delta_cs_abs)),
        "delta_chair_s_rel_pct": float(delta_cs_rel),
        # Per-caption fix/break counts
        "n_fixed": n_fixed,
        "n_fixed_ci95": [int(np.percentile(boot_n_fixed, 2.5)),
                         int(np.percentile(boot_n_fixed, 97.5))],
        "n_broken": n_broken,
        "n_broken_ci95": [int(np.percentile(boot_n_broken, 2.5)),
                          int(np.percentile(boot_n_broken, 97.5))],
        "net_fix_minus_break": n_fixed - n_broken,
        # McNemar exact-binomial test on the (fixed, broken) discordant pairs
        "mcnemar_p_two_sided": _mcnemar_exact(n_fixed, n_broken),
    }


def _mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test on discordant counts (b, c).
    Tests H0: P(fix) = P(break) given the intervention changed the outcome.
    """
    n = b + c
    if n == 0:
        return 1.0
    smaller = min(b, c)
    # P(X <= smaller) under Binomial(n, 0.5)
    p_one = sum(math.comb(n, k) for k in range(smaller + 1)) / (2 ** n)
    return min(1.0, 2.0 * p_one)


def _process_one(input_path: Path, n_boot: int, seed: int):
    data = json.loads(input_path.read_text(encoding="utf-8"))
    per_image = data.get("per_image", [])
    if not per_image:
        print(f"[skip] {input_path}: no per_image array")
        return None
    arrs = _per_image_arrays(per_image)
    return _bootstrap_metrics(arrs, n_boot, seed)


def _print_row(label: str, row: dict):
    if row is None:
        return
    rel = row["delta_chair_i_rel_pct"]
    rel_lo, rel_hi = row["delta_chair_i_rel_ci95_pct"]
    nf, nfl, nfh = row["n_fixed"], *row["n_fixed_ci95"]
    nb, nbl, nbh = row["n_broken"], *row["n_broken_ci95"]
    mp = row["mcnemar_p_two_sided"]
    print(f"  {label}")
    print(f"    n={row['n_images']}  baseline_chair_i={row['baseline_chair_i']:.4f}  "
          f"intervention_chair_i={row['intervention_chair_i']:.4f}")
    print(f"    delta_chair_i_rel = {rel:+.2f}%   95% CI [{rel_lo:+.2f}%, {rel_hi:+.2f}%]")
    print(f"    n_fixed = {nf}  CI [{nfl}, {nfh}]    n_broken = {nb}  CI [{nbl}, {nbh}]")
    print(f"    net = {row['net_fix_minus_break']}    McNemar p (two-sided) = {mp:.4f}")
    print()


def main():
    args = parse_args()
    if not args.input and not args.batch_glob:
        raise SystemExit("Specify --input or --batch-glob.")

    out: dict = {}
    if args.input:
        ip = Path(args.input)
        row = _process_one(ip, args.n_boot, args.seed)
        out[str(ip)] = row
        _print_row(ip.name, row)
        out_path = Path(args.output) if args.output else ip.with_name(f"{ip.stem}_ci.json")
    else:
        matches = sorted(glob.glob(args.batch_glob))
        if not matches:
            raise SystemExit(f"No files matched {args.batch_glob}")
        print(f"Bootstrapping CIs for {len(matches)} files (n_boot={args.n_boot})...\n")
        for m in matches:
            ip = Path(m)
            row = _process_one(ip, args.n_boot, args.seed)
            out[str(ip)] = row
            _print_row(ip.name, row)
        out_path = Path(args.output) if args.output else Path("results/probe/bootstrap_cis.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
