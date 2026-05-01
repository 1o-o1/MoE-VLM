#!/usr/bin/env python
# scripts/recompute_chair_from_cached.py
"""
Recompute CHAIR-i, CHAIR-s, n_fixed, n_broken from cached per-image records,
using the duplicates-preserving positional CHAIR labeler. No model inference.

Why: the original sweep scripts used `labeler.compute_chair_i()` (the legacy
dict-keyed version), which collapses repeated object mentions. After the
labeler fix that added `compute_chair_i_positional()`, the cached numbers
slightly under-count duplicate hallucinations. This script re-derives the
metrics from each per-image record's cached `caption` and `gt_objects` using
the new labeler, and writes a sibling `*_chair_v2.json` so the original is
preserved.

Usage:
  python scripts/recompute_chair_from_cached.py --input results/alpha_sweep/alpha_0.3.json
  python scripts/recompute_chair_from_cached.py --batch-glob 'results/alpha_*/alpha_*.json'
"""
import argparse
import glob
import json
from pathlib import Path

from src.data.chair_labeler import CHAIRLabeler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=None,
                   help="Single per-image JSON to recompute. Mutually exclusive with --batch-glob.")
    p.add_argument("--batch-glob", default=None,
                   help="Glob pattern (e.g. 'results/alpha_*/alpha_*.json'). Recomputes each match.")
    p.add_argument("--output", default=None,
                   help="Output path. If omitted, writes <input_stem>_chair_v2.json next to input.")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def _recompute_one_record(rec: dict, labeler: CHAIRLabeler) -> dict:
    """Return a NEW per-image record with chair_i/chair_s recomputed via the
    positional labeler. The dict-keyed `token_labels` and `hallucinated_tokens`
    fields are preserved (HTML viz uses them and tolerates duplicate-collapse).
    """
    new_rec = dict(rec)
    for cond in ("baseline", "intervention"):
        if cond not in rec:
            continue
        block = dict(rec[cond])
        caption = block.get("caption", "")
        if not caption:
            new_rec[cond] = block
            continue
        gt = rec.get("gt_objects", [])
        tokens = caption.split()
        block["chair_i"] = labeler.compute_chair_i_positional(tokens, gt)
        block["chair_s"] = labeler.compute_chair_s_positional(tokens, gt)
        new_rec[cond] = block
    if "baseline" in new_rec and "intervention" in new_rec:
        new_rec["delta_chair_i"] = (
            new_rec["baseline"]["chair_i"] - new_rec["intervention"]["chair_i"]
        )
    return new_rec


def _aggregate(per_image: list[dict]) -> dict:
    """Return a summary row from a recomputed per_image list. Mirrors the
    summary shape produced by `08_alpha_sweep.py::main`."""
    n = len(per_image)
    if n == 0:
        return {"n_images": 0}
    ci_b = [p["baseline"]["chair_i"]      for p in per_image if "baseline" in p]
    ci_i = [p["intervention"]["chair_i"]  for p in per_image if "intervention" in p]
    cs_b = [p["baseline"]["chair_s"]      for p in per_image if "baseline" in p]
    cs_i = [p["intervention"]["chair_s"]  for p in per_image if "intervention" in p]
    return {
        "n_images": n,
        "baseline_chair_i":     sum(ci_b) / len(ci_b) if ci_b else 0.0,
        "intervention_chair_i": sum(ci_i) / len(ci_i) if ci_i else 0.0,
        "baseline_chair_s":     sum(cs_b) / len(cs_b) if cs_b else 0.0,
        "intervention_chair_s": sum(cs_i) / len(cs_i) if cs_i else 0.0,
        "n_fixed":  sum(1 for p in per_image
                        if p.get("baseline", {}).get("chair_i", 0) > 0
                        and p.get("intervention", {}).get("chair_i", 0) == 0),
        "n_broken": sum(1 for p in per_image
                        if p.get("baseline", {}).get("chair_i", 0) == 0
                        and p.get("intervention", {}).get("chair_i", 0) > 0),
    }


def _process_one(input_path: Path, output_path: Path, labeler: CHAIRLabeler,
                 quiet: bool = False):
    data = json.loads(input_path.read_text(encoding="utf-8"))

    # Files come in two shapes:
    #   alpha_sweep/alpha_*.json           {"summary": {...}, "per_image": [...]}
    #   mask_sweep/mask_*.json             same shape
    #   alpha_single_t*/summary.json       {"rows": [{summary}, ...], "per_image": [...]}? -- check
    # The recomputation only needs `per_image`. Be defensive.
    per_image = data.get("per_image", [])
    if not per_image and "rows" in data:
        # Some summaries are top-level rollups without per_image — skip.
        if not quiet:
            print(f"  [skip] {input_path}: no per_image array (rollup-only)")
        return

    new_per_image = [_recompute_one_record(rec, labeler) for rec in per_image]
    new_summary = _aggregate(new_per_image)

    out = {
        "summary": new_summary,
        "per_image": new_per_image,
        "_source": str(input_path),
        "_recompute_note": "CHAIR recomputed via compute_chair_i_positional / compute_chair_s_positional. Original record preserved at _source.",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    if not quiet:
        # Diff vs original summary for quick eyeball
        old = data.get("summary", {})
        if isinstance(old, dict) and "baseline_chair_i" in old:
            ob = old["baseline_chair_i"]; oi = old["intervention_chair_i"]
            nb = new_summary["baseline_chair_i"]; ni = new_summary["intervention_chair_i"]
            print(f"  {input_path.name}:")
            print(f"    baseline_chair_i:     {ob:.4f} -> {nb:.4f}  (d={nb-ob:+.4f})")
            print(f"    intervention_chair_i: {oi:.4f} -> {ni:.4f}  (d={ni-oi:+.4f})")
            print(f"    n_fixed: {old.get('n_fixed','?')} -> {new_summary['n_fixed']}, "
                  f"n_broken: {old.get('n_broken','?')} -> {new_summary['n_broken']}")
        else:
            print(f"  {input_path.name}: wrote {output_path.name} (no comparable original summary)")


def main():
    args = parse_args()
    if not args.input and not args.batch_glob:
        raise SystemExit("Specify --input or --batch-glob.")
    if args.input and args.batch_glob:
        raise SystemExit("--input and --batch-glob are mutually exclusive.")

    labeler = CHAIRLabeler()

    if args.input:
        ip = Path(args.input)
        op = Path(args.output) if args.output else ip.with_name(f"{ip.stem}_chair_v2.json")
        _process_one(ip, op, labeler, quiet=args.quiet)
        if not args.quiet:
            print(f"\nWrote {op}")
        return

    matches = sorted(glob.glob(args.batch_glob))
    if not matches:
        raise SystemExit(f"No files matched {args.batch_glob}")
    if not args.quiet:
        print(f"Recomputing CHAIR for {len(matches)} files matching {args.batch_glob}")
    for m in matches:
        ip = Path(m)
        op = ip.with_name(f"{ip.stem}_chair_v2.json")
        _process_one(ip, op, labeler, quiet=args.quiet)


if __name__ == "__main__":
    main()
