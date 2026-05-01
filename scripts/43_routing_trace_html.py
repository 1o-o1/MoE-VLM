#!/usr/bin/env python
# scripts/43_routing_trace_html.py
"""
Viz 4 — Routing trace HTML (`routing_trace.html`).

For a small set of cherry-picked images, show the per-token probe scores
that drive the probe-conditional intervention. Each token in the
INTERVENTION caption is colour-coded by its hallucination probability under
the gate-vector probe; tokens above the threshold are the ones that would
trigger suppression.

This is the mechanistic companion to the qualitative `before_after_v2.html`
viewer — it shows *which* tokens triggered the intervention.

Inputs:
  results/unified_primitive/conds/{soft_alpha, probe_conditional}.json
  results/probe/probe_inference_logits.npz   (logits-trained probe)
  results/gates_logits/<image_id>.pt          (per-token raw logits)

Cherry-pick strategy: 6 images covering tier-B (probe fixed, others didn't),
tier-D (all primitives fixed — easy mechanism cases), and tier-E (high-CHAIR
dramatic fixes).

Output:
  results/figures/routing_trace.html
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


# Tier-B: probe-conditional fixed where soft did NOT (the headline).
# Tier-D: all 4 primitives FIXED — easy "everyone agrees" cases.
# Tier-E: high-CHAIR cases where probe-cond + soft fixed but others didn't.
DEFAULT_PICKS = [
    ("B", 184791),  # probe fixed, soft regressed
    ("B", 222564),  # probe + hard fixed
    ("D", 336777),  # all 4 fixed, base CHAIR=1.00
    ("D", 129001),  # all 4 fixed, base CHAIR=0.50
    ("E", 479057),  # base CHAIR=1.00, soft+probe fixed
    ("E", 580041),  # base CHAIR=0.50, soft+probe fixed
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--logits_cache_dir",  default="results/gates_logits")
    p.add_argument("--probe_npz",         default="results/probe/probe_inference_logits.npz")
    p.add_argument("--soft_json",         default="results/unified_primitive/conds/soft_alpha.json")
    p.add_argument("--probe_json",        default="results/unified_primitive/conds/probe_conditional.json")
    p.add_argument("--image_root_local",  default="images")
    p.add_argument("--output",            default="results/figures/routing_trace.html")
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def _load_probe(npz_path):
    """Return a callable that maps a 48-d feature row to a probability."""
    if not Path(npz_path).exists():
        raise FileNotFoundError(
            f"{npz_path} missing. Build it with scripts/_export_logits_probe.py "
            "(must be run on DGX where the moellava vendor module is available)."
        )
    d = np.load(npz_path)
    mean, scale, coef = d["scaler_mean"], d["scaler_scale"], d["coef"]
    intercept = float(d["intercept"])

    def _score(features: np.ndarray) -> np.ndarray:
        x = (features - mean) / scale
        z = x @ coef + intercept
        return 1.0 / (1.0 + np.exp(-z))

    return _score, {
        "auroc_holdout": float(d["auroc_holdout"]),
        "auroc_cv_mean": float(d["auroc_cv_mean"]),
        "feature_dim":   int(d["feature_dim"]),
    }


def _load_per_token_features(image_id: int, logits_dir: str,
                              n_layers: int = 12, n_experts: int = 4):
    """Load logits for one image, return (n_decode_tokens, n_layers*n_experts)."""
    path = Path(logits_dir) / f"{image_id}.pt"
    if not path.exists():
        return None
    g = torch.load(path, map_location="cpu", weights_only=False)
    layer_keys = sorted(g.keys())
    if len(layer_keys) != n_layers:
        return None
    # Each tensor is [n_decode_tokens, n_experts]
    n_tokens = min(g[k].shape[0] for k in layer_keys)
    rows = []
    for t in range(n_tokens):
        per_layer = [g[k][t].float().numpy() for k in layer_keys]
        rows.append(np.concatenate(per_layer))
    return np.asarray(rows, dtype=np.float32)


def _color_for_score(score: float) -> str:
    """Map probe score [0, 1] → background colour. High = red, low = neutral."""
    if score >= 0.8:
        return "#c0392b"  # deep red
    if score >= 0.6:
        return "#e67e22"  # orange
    if score >= 0.4:
        return "#f1c40f"  # yellow
    if score >= 0.2:
        return "#bdc3c7"  # light grey
    return "transparent"


def _highlight_caption_with_scores(caption: str, scores: np.ndarray,
                                    threshold: float) -> tuple[str, int, int]:
    """Render the caption with per-token colour by probe score.
    Returns (html, n_above_threshold, n_total)."""
    tokens = caption.split()
    n = min(len(tokens), len(scores))
    if n == 0:
        return f"<i>{caption}</i>", 0, 0

    parts = []
    n_above = 0
    for i in range(n):
        score = float(scores[i])
        bg = _color_for_score(score)
        text_color = "white" if score >= 0.6 else "black"
        if score >= threshold:
            n_above += 1
        marker = "★" if score >= threshold else ""
        title = f"score={score:.3f}{' (suppressed)' if score >= threshold else ''}"
        parts.append(
            f'<span title="{title}" '
            f'style="background:{bg};color:{text_color};padding:1px 4px;'
            f'border-radius:3px;margin:1px;display:inline-block">'
            f'{tokens[i]}<sup style="font-size:0.65em;opacity:0.85">{score:.2f}{marker}</sup></span>'
        )
    # Tokens beyond what we have features for (rare; off-by-one tail) — print as-is
    if len(tokens) > n:
        parts.extend([
            f'<span style="background:#eee;padding:1px 4px;border-radius:3px;margin:1px;display:inline-block">'
            f'{w}<sup style="font-size:0.65em;opacity:0.6">--</sup></span>'
            for w in tokens[n:]
        ])
    return " ".join(parts), n_above, len(tokens)


def main():
    args = parse_args()

    print(f"[viz4] loading probe from {args.probe_npz}")
    probe_fn, probe_meta = _load_probe(args.probe_npz)
    print(f"[viz4] probe: feature_dim={probe_meta['feature_dim']}, "
          f"AUROC holdout={probe_meta['auroc_holdout']:.3f}, "
          f"CV={probe_meta['auroc_cv_mean']:.3f}")

    soft_lookup  = {p["image_id"]: p for p in json.load(open(args.soft_json))["per_image"]}
    probe_lookup = {p["image_id"]: p for p in json.load(open(args.probe_json))["per_image"]}

    rows = []
    for tier, iid in DEFAULT_PICKS:
        soft_rec = soft_lookup.get(iid)
        probe_rec = probe_lookup.get(iid)
        if soft_rec is None or probe_rec is None:
            print(f"[viz4] WARNING: image {iid} missing in unified eval")
            continue
        feats = _load_per_token_features(iid, args.logits_cache_dir)
        if feats is None:
            print(f"[viz4] WARNING: logits for {iid} missing locally; skipping")
            continue
        scores = probe_fn(feats)

        base_caption = soft_rec["baseline"]["caption"]
        soft_caption = soft_rec["intervention"]["caption"]
        probe_caption = probe_rec["intervention"]["caption"]

        base_html, n_b_above, n_b_total = _highlight_caption_with_scores(
            base_caption, scores, args.threshold)

        rows.append({
            "tier": tier,
            "image_id": iid,
            "image_path_local": f"{args.image_root_local}/COCO_val2014_{iid:012d}.jpg",
            "gt_objects": soft_rec["gt_objects"],
            "base_caption": base_caption,
            "base_caption_html": base_html,
            "base_chair_i":  soft_rec["baseline"]["chair_i"],
            "soft_caption": soft_caption,
            "soft_chair_i":  soft_rec["intervention"]["chair_i"],
            "soft_halluc":   soft_rec["intervention"]["hallucinated_tokens"],
            "probe_caption": probe_caption,
            "probe_chair_i": probe_rec["intervention"]["chair_i"],
            "probe_halluc":  probe_rec["intervention"]["hallucinated_tokens"],
            "n_above_threshold": n_b_above,
            "n_tokens_with_score": n_b_total,
        })

    body_html_parts = []
    for r in rows:
        gt_str = ", ".join(sorted(r["gt_objects"]))
        body_html_parts.append(f"""
<div style="border:1px solid #ddd;border-radius:6px;padding:12px;margin:12px 0;background:#fafafa">
  <div style="display:flex;gap:14px;align-items:flex-start">
    <div style="flex-shrink:0">
      <img src="{r['image_path_local']}" style="max-width:280px;max-height:200px;border-radius:4px"
           onerror="this.style.display='none'"/>
      <div style="font-size:0.75em;color:#666;margin-top:4px">tier {r['tier']} · img_id={r['image_id']}</div>
      <div style="font-size:0.7em;color:#888">GT: {gt_str}</div>
    </div>
    <div style="flex:1;min-width:0">
      <div style="background:#fff;padding:8px 10px;border-radius:4px;margin-bottom:6px">
        <div style="font-size:0.8em;color:#666;font-weight:bold">
          BASELINE caption (CHAIR-i={r['base_chair_i']:.2f})
          &nbsp;·&nbsp; per-token probe score on RAW LOGITS
        </div>
        <div style="margin-top:6px;font-size:0.95em;line-height:2.0">{r['base_caption_html']}</div>
        <div style="font-size:0.7em;color:#888;margin-top:4px">
          {r['n_above_threshold']} / {r['n_tokens_with_score']} tokens have probe score ≥ {0.5:.1f}
        </div>
      </div>
      <table style="width:100%;border-collapse:collapse;background:#fff;border-radius:4px">
        <tbody>
          <tr>
            <td style="vertical-align:top;padding:8px;border-right:1px solid #ddd;width:50%">
              <div style="font-size:0.75em;color:#666;font-weight:bold">SOFT α=0.3 (blanket)
                &nbsp;·&nbsp; CHAIR-i={r['soft_chair_i']:.2f}</div>
              <div style="font-size:0.9em;margin-top:4px">{r['soft_caption']}</div>
              {("<div style='font-size:0.75em;color:#c0392b;margin-top:4px'>hallucinated: " + ", ".join(r['soft_halluc']) + "</div>") if r['soft_halluc'] else ""}
            </td>
            <td style="vertical-align:top;padding:8px;width:50%">
              <div style="font-size:0.75em;color:#666;font-weight:bold">PROBE-CONDITIONAL α=0.3 thr=0.5
                &nbsp;·&nbsp; CHAIR-i={r['probe_chair_i']:.2f}</div>
              <div style="font-size:0.9em;margin-top:4px">{r['probe_caption']}</div>
              {("<div style='font-size:0.75em;color:#c0392b;margin-top:4px'>hallucinated: " + ", ".join(r['probe_halluc']) + "</div>") if r['probe_halluc'] else ""}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</div>""")

    legend_html = """
<div style="background:#1c1c2e;color:#e0e0e6;padding:14px 16px;border-radius:6px;margin-bottom:14px">
  <h2 style="color:white;margin:0 0 6px 0;font-size:1.2em">Per-token routing-probe trace</h2>
  <div style="font-size:0.9em;color:#bbbbcc">
    Each token in the BASELINE caption is colour-coded by its hallucination
    probability under the gate-vector probe trained on raw router logits
    (AUROC holdout = {auroc_h:.3f}, 5-fold CV = {auroc_cv:.3f}). Tokens with
    score ≥ 0.5 (★) are the ones that the probe-conditional intervention would
    suppress at the final MoE layer. Hover for the exact score.
  </div>
  <div style="margin-top:8px;font-size:0.85em">
    score &lt; 0.20:&nbsp; <span style="background:transparent;border:1px solid #888;padding:1px 5px;border-radius:3px">low</span>
    &nbsp;0.20–0.40: <span style="background:#bdc3c7;padding:1px 5px;border-radius:3px">grey</span>
    &nbsp;0.40–0.60: <span style="background:#f1c40f;padding:1px 5px;border-radius:3px">yellow</span>
    &nbsp;0.60–0.80: <span style="background:#e67e22;color:white;padding:1px 5px;border-radius:3px">orange</span>
    &nbsp;≥ 0.80: <span style="background:#c0392b;color:white;padding:1px 5px;border-radius:3px">red (★ above threshold)</span>
  </div>
</div>""".format(
        auroc_h=probe_meta["auroc_holdout"],
        auroc_cv=probe_meta["auroc_cv_mean"],
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Routing-probe trace — per-token mechanism</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:18px;max-width:1500px;color:#222}}
h1{{margin-bottom:6px;font-size:1.4em}}
sup{{font-size:0.7em}}
</style>
</head><body>

<h1>Routing-probe trace — what does the probe-conditional intervention actually look at?</h1>

{legend_html}

{"".join(body_html_parts)}

<p style="font-size:0.85em;color:#666;margin-top:18px">
  Tier B = probe-conditional fixed where soft α-blanket did not.
  Tier D = all four primitives fixed (cleanest mechanism case).
  Tier E = high baseline-CHAIR cases where soft + probe fixed.
  Source: <code>results/unified_primitive/conds/*.json</code>,
  <code>results/probe/probe_inference_logits.npz</code>,
  <code>results/gates_logits/&lt;image_id&gt;.pt</code>.
</p>

</body></html>"""

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viz4] wrote {args.output}  ({len(rows)} routing traces)")


if __name__ == "__main__":
    main()
