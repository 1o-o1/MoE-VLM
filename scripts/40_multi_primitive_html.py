#!/usr/bin/env python
# scripts/40_multi_primitive_html.py
"""
Viz 1 — Multi-primitive caption HTML (`before_after_v2.html`).

For each of the 500 images in the unified primitive eval, render one row
showing the baseline caption alongside ALL FOUR intervention captions
(soft α, hard mask, logit-shift, probe-conditional) with hallucinated
tokens highlighted. This is the qualitative companion to Table 7f in the
report.

Inputs:
  results/unified_primitive/conds/{soft_alpha, hard_mask,
                                   logit_shift, probe_conditional}.json
  results/figures/images/COCO_val2014_*.jpg     (already cached locally)

Output:
  results/figures/before_after_v2.html

Sort order: rows where probe-conditional fixed and blanket broke (or any
asymmetric verdicts among the 4 primitives) come first; then rows fixed by
multiple primitives; then unchanged; then rows broken by all primitives.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PRIMITIVES = ["soft_alpha", "hard_mask", "logit_shift", "probe_conditional"]

PRETTY_NAME = {
    "soft_alpha":         "soft α=0.3 (blanket)",
    "hard_mask":          "hard −∞ mask",
    "logit_shift":        "logit-shift δ=1.20",
    "probe_conditional":  "probe-cond α=0.3 thr=0.5",
}

VERDICT_COLOURS = {
    "FIXED":     "#27ae60",
    "IMPROVED":  "#3498db",
    "UNCHANGED": "#95a5a6",
    "REGRESSED": "#e67e22",
    "BROKEN":    "#e74c3c",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--unified_dir", default="results/unified_primitive/conds")
    p.add_argument("--ci_paths", nargs="*", default=None,
                   help="Optional list of bootstrap-CI JSONs to reference in header.")
    p.add_argument("--image_root_remote", default="/home/researcher/cs6384_hallucination/data/coco/val2014",
                   help="DGX-side image path prefix to strip.")
    p.add_argument("--image_root_local", default="images",
                   help="Local image dir relative to the HTML file.")
    p.add_argument("--output", default="results/figures/before_after_v2.html")
    p.add_argument("--n_max", type=int, default=500)
    return p.parse_args()


def _verdict(base_ci: float, int_ci: float) -> str:
    if base_ci > 0 and int_ci == 0:
        return "FIXED"
    if base_ci == 0 and int_ci > 0:
        return "BROKEN"
    if base_ci > int_ci:
        return "IMPROVED"
    if base_ci < int_ci:
        return "REGRESSED"
    return "UNCHANGED"


def _highlight(caption: str, token_labels: dict[str, str]) -> str:
    out = []
    for word in caption.split():
        clean = word.strip(".,!?;:\"'()[]{}")
        label = token_labels.get(word) or token_labels.get(clean, "neutral")
        if label == "hallucinated":
            out.append(
                f'<span style="background:#ff6b6b;color:white;font-weight:bold;'
                f'padding:1px 3px;border-radius:2px">{word}</span>'
            )
        elif label == "grounded":
            out.append(
                f'<span style="background:#a8e6cf;padding:1px 3px;'
                f'border-radius:2px">{word}</span>'
            )
        else:
            out.append(word)
    return " ".join(out)


def _local_image_path(remote_path: str, remote_root: str, local_root: str) -> str:
    """Convert /home/.../data/coco/val2014/COCO_val2014_X.jpg → images/COCO_val2014_X.jpg."""
    name = Path(remote_path).name
    return f"{local_root}/{name}"


def _row_score(verdicts: dict[str, str]) -> tuple:
    """Sort key: rows where primitives DISAGREE (asymmetric verdicts) come first.
    Within disagreement, rows where probe-conditional FIXED beat blanket BROKEN
    come first (the headline finding). Then rows where any primitive fixed.
    Tie-break by total caption-change count (more change first)."""
    # Primary: probe_cond verdict
    probe_v = verdicts.get("probe_conditional", "UNCHANGED")
    soft_v = verdicts.get("soft_alpha", "UNCHANGED")

    # Tier 0: probe fixed but blanket broke (the dramatic story)
    if probe_v == "FIXED" and soft_v == "BROKEN":
        tier = 0
    # Tier 1: probe fixed but blanket didn't fix
    elif probe_v == "FIXED" and soft_v != "FIXED":
        tier = 1
    # Tier 2: any primitive fixed
    elif "FIXED" in verdicts.values():
        tier = 2
    # Tier 3: any IMPROVED
    elif "IMPROVED" in verdicts.values():
        tier = 3
    # Tier 4: all UNCHANGED
    elif all(v == "UNCHANGED" for v in verdicts.values()):
        tier = 4
    # Tier 5: any REGRESSED
    elif "REGRESSED" in verdicts.values():
        tier = 5
    # Tier 6: any BROKEN (worst)
    else:
        tier = 6

    # Tie-break: number of distinct verdict tags (more disagreement = more interesting)
    distinct_count = -len(set(verdicts.values()))
    return (tier, distinct_count)


def main():
    args = parse_args()
    out_path = Path(args.output)

    # Load all 4 conditions, indexed by image_id
    conds: dict[str, dict[int, dict]] = {}
    summaries: dict[str, dict] = {}
    for prim in PRIMITIVES:
        d = json.load(open(f"{args.unified_dir}/{prim}.json"))
        conds[prim] = {p["image_id"]: p for p in d["per_image"]}
        summaries[prim] = d["summary"]

    # All 4 share the same image_ids. Pick the soft_alpha order as canonical.
    image_ids = list(conds["soft_alpha"].keys())[:args.n_max]

    # Gather per-row verdicts
    rows = []
    for iid in image_ids:
        per_prim_records = {prim: conds[prim][iid] for prim in PRIMITIVES}
        rec = per_prim_records["soft_alpha"]
        verdicts = {
            prim: _verdict(per_prim_records[prim]["baseline"]["chair_i"],
                           per_prim_records[prim]["intervention"]["chair_i"])
            for prim in PRIMITIVES
        }
        rows.append({
            "image_id": iid,
            "image_path": rec["image_path"],
            "gt_objects": rec["gt_objects"],
            "baseline": rec["baseline"],
            "by_primitive": per_prim_records,
            "verdicts": verdicts,
        })

    rows.sort(key=lambda r: _row_score(r["verdicts"]))

    # Build the per-image HTML rows
    body_chunks = []
    for row in rows:
        gt_str = ", ".join(sorted(row["gt_objects"]))
        img_local = _local_image_path(row["image_path"],
                                      args.image_root_remote,
                                      args.image_root_local)
        base = row["baseline"]
        base_ci = base["chair_i"]
        baseline_html = _highlight(base["caption"], base["token_labels"])

        # Per-primitive cells
        prim_cells = []
        for prim in PRIMITIVES:
            r = row["by_primitive"][prim]["intervention"]
            verdict = row["verdicts"][prim]
            tag_color = VERDICT_COLOURS[verdict]
            int_ci = r["chair_i"]
            int_html = _highlight(r["caption"], r["token_labels"])
            prim_cells.append(f"""
            <td style="vertical-align:top;padding:8px;border-left:1px solid #ddd;width:25%">
              <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px">
                <span style="background:{tag_color};color:white;padding:2px 8px;
                             border-radius:8px;font-size:0.75em;font-weight:bold">{verdict}</span>
                <span style="color:#888;font-size:0.75em">CHAIR-i={int_ci:.2f}</span>
              </div>
              <div style="font-size:0.9em">{int_html}</div>
            </td>""")

        body_chunks.append(f"""
        <div style="border:1px solid #ddd;border-radius:6px;padding:10px;margin:8px 0;background:#fafafa">
          <div style="display:flex;gap:14px;align-items:flex-start">
            <div style="flex-shrink:0">
              <img src="{img_local}" style="max-width:240px;max-height:180px;border-radius:4px"
                   onerror="this.style.display='none'"/>
              <div style="font-size:0.75em;color:#666;margin-top:4px">img_id={row['image_id']}</div>
              <div style="font-size:0.7em;color:#888;margin-top:2px">GT: {gt_str}</div>
            </div>
            <div style="flex:1;min-width:0">
              <div style="background:#fff;padding:6px 10px;border-radius:4px;margin-bottom:6px">
                <div style="font-size:0.75em;color:#666;font-weight:bold">BASELINE  (CHAIR-i={base_ci:.2f})</div>
                <div style="font-size:0.95em;margin-top:3px">{baseline_html}</div>
              </div>
              <table style="width:100%;border-collapse:collapse;background:#fff;border-radius:4px">
                <thead>
                  <tr>{"".join(f'<th style="padding:6px 8px;font-size:0.75em;color:#666;border-left:1px solid #ddd;text-align:left">{PRETTY_NAME[p]}</th>' for p in PRIMITIVES)}</tr>
                </thead>
                <tbody><tr>{"".join(prim_cells)}</tr></tbody>
              </table>
            </div>
          </div>
        </div>""")

    # Header — per-primitive Δ summary table
    header_rows = []
    for prim in PRIMITIVES:
        s = summaries[prim]
        delta_pct = s["delta_chair_i_rel_pct"]
        header_rows.append(
            f"<tr>"
            f"<td><b>{PRETTY_NAME[prim]}</b></td>"
            f"<td>{s['baseline_chair_i']:.4f}</td>"
            f"<td>{s['intervention_chair_i']:.4f}</td>"
            f"<td style='color:{'#27ae60' if delta_pct < 0 else '#e74c3c'};font-weight:bold'>{delta_pct:+.2f}%</td>"
            f"<td>{s['n_fixed']}</td>"
            f"<td>{s['n_broken']}</td>"
            f"<td>{s['fluency_f1_grounded']:.3f}</td>"
            f"</tr>"
        )

    # Verdict-distribution counts across all rows
    verdict_counts: dict[str, dict[str, int]] = {p: {v: 0 for v in VERDICT_COLOURS} for p in PRIMITIVES}
    for row in rows:
        for p, v in row["verdicts"].items():
            verdict_counts[p][v] += 1

    verdict_legend = "  ".join(
        f'<span style="background:{c};color:white;padding:2px 8px;border-radius:8px;font-size:0.85em">{v}</span>'
        for v, c in VERDICT_COLOURS.items()
    )

    title = "Multi-primitive caption viewer — unified eval (StableLM-1.6B-4e, 500 COCO val2014 imgs, α=0.3)"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:18px;max-width:1500px;color:#222}}
h1{{margin-bottom:4px;font-size:1.4em}}
table.sumtable{{border-collapse:collapse;margin-top:8px;font-size:0.9em}}
table.sumtable th, table.sumtable td{{padding:5px 10px;border-bottom:1px solid #ddd;text-align:left}}
table.sumtable th{{background:#f0f3f7;color:#444}}
.banner{{background:#1c1c2e;color:#e0e0e6;padding:12px 16px;border-radius:6px;margin-bottom:14px}}
</style>
</head><body>

<div class="banner">
  <h1 style="color:white;margin:0">{title}</h1>
  <div style="font-size:0.9em;color:#bbbbcc;margin-top:4px">
    Same baseline (CHAIR-i = 0.0691) shared across all four primitives.
    Source: <code>results/unified_primitive/conds/*.json</code>.
  </div>
</div>

<div>
  <h3 style="margin:6px 0">Per-primitive summary</h3>
  <table class="sumtable">
    <tr><th>Primitive</th><th>Baseline CHAIR-i</th><th>Intervention</th>
        <th>Δ rel</th><th>n_fixed</th><th>n_broken</th><th>Fluency F1</th></tr>
    {''.join(header_rows)}
  </table>
</div>

<div style="margin-top:14px">
  <h3 style="margin:6px 0">Verdict distribution across {len(rows)} images</h3>
  <table class="sumtable">
    <tr><th>Primitive</th>{''.join(f'<th>{v}</th>' for v in VERDICT_COLOURS)}</tr>
    {''.join(
        f'<tr><td><b>{PRETTY_NAME[p]}</b></td>'
        + ''.join(f'<td>{verdict_counts[p][v]}</td>' for v in VERDICT_COLOURS)
        + '</tr>'
        for p in PRIMITIVES
    )}
  </table>
</div>

<p style="margin-top:14px;font-size:0.9em;color:#444">
  <b>Token highlight legend:</b>
  <span style="background:#ff6b6b;color:white;padding:1px 4px;border-radius:2px;font-weight:bold">hallucinated</span>
  &nbsp; <span style="background:#a8e6cf;padding:1px 4px;border-radius:2px">grounded</span>
  &nbsp; (others = neutral)
</p>
<p style="font-size:0.9em;color:#444">
  <b>Verdict legend:</b> {verdict_legend}
</p>
<p style="font-size:0.85em;color:#666">
  Sort: probe-fixed-blanket-broke first → other probe-cond fixes → any-primitive fixes →
  any improvements → unchanged → regressions → all-broken last. Tie-break: more verdict diversity first.
</p>

{''.join(body_chunks)}

</body></html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viz1] wrote {out_path} — {len(rows)} rows")

    # Verify image refs against local cache
    img_dir = out_path.parent / args.image_root_local
    n_total = sum(1 for _ in re.finditer(rf'src="{re.escape(args.image_root_local)}/', html))
    n_missing = 0
    for row in rows:
        local = img_dir / Path(row["image_path"]).name
        if not local.exists():
            n_missing += 1
    print(f"[viz1] image cache: {n_total} refs in HTML, {n_missing} missing locally")
    if n_missing > 0:
        print(f"[viz1] WARNING: {n_missing} thumbnails not in {img_dir}; "
              "run scripts/fix_html_images.py to pull them.")


if __name__ == "__main__":
    main()
