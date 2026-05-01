#!/usr/bin/env python
# scripts/44_dashboard_html.py
"""
Viz 5 — Aggregate dashboard (`index.html`).

A single landing page tying together every figure and HTML viz the project
produces. Designed for: GitHub README first-impression, presentation demo
first slide, and prof/lab quick-glance reproducibility.

Inputs (all already on disk):
  results/probe/{metrics, comparison}.json
  results/probe/logit_ablation.json
  results/probe/stability.json
  results/alpha_sweep/alpha_0.3_chair_v2_ci.json
  results/unified_primitive/summary.json
  results/random_null/summary.json
  results/mme/{baseline,alpha_0.3}.json
  results/figures/*.{pdf,png,html}     (relative-linked from the dashboard)

Output:
  results/figures/index.html
"""
import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/figures/index.html")
    p.add_argument("--fig_dir", default="results/figures")
    return p.parse_args()


def _safe_load(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return None


def _ci_str(ci_pair):
    if ci_pair is None:
        return ""
    return f"[{ci_pair[0]:+.1f}%, {ci_pair[1]:+.1f}%]"


def main():
    args = parse_args()
    out_path = Path(args.output)

    # ---- Load all the source numbers ----
    probe_m = _safe_load("results/probe/metrics.json") or {}
    probe_phi2 = _safe_load("results/phi2/probe/metrics.json") or {}
    logit_ab = _safe_load("results/probe/logit_ablation.json") or {}
    stab_s = _safe_load("results/probe/stability.json") or {}
    stab_p = _safe_load("results/phi2/probe/stability.json") or {}

    alpha_ci_raw = _safe_load("results/alpha_sweep/alpha_0.3_chair_v2_ci.json") or {}
    alpha_ci = next(iter(alpha_ci_raw.values())) if isinstance(alpha_ci_raw, dict) and len(alpha_ci_raw) == 1 else alpha_ci_raw

    unified = _safe_load("results/unified_primitive/summary.json") or {"summaries": {}}
    null = _safe_load("results/random_null/summary.json") or {"rows": []}

    mme_b = _safe_load("results/mme/baseline.json") or {"summary": {"subtasks": {}}}
    mme_a = _safe_load("results/mme/alpha_0.3.json") or {"summary": {"subtasks": {}}}

    # ---- Headline cards ----
    card_probe_auroc = probe_m.get("auroc", 0)
    card_lgbm_auroc = max(
        (r["auroc_holdout"] for r in logit_ab.get("rows", [])
         if r.get("name") == "router_logits/LightGBM"),
        default=0,
    )
    card_alpha_delta = alpha_ci.get("delta_chair_i_rel_pct", 0)
    card_alpha_p = alpha_ci.get("mcnemar_p_two_sided", 1.0)
    card_alpha_ci = alpha_ci.get("delta_chair_i_rel_ci95_pct", [0, 0])

    pc = unified.get("summaries", {}).get("probe_conditional", {})
    card_pc_delta = pc.get("delta_chair_i_rel_pct", 0)

    mme_e_b = mme_b.get("summary", {}).get("subtasks", {}).get("existence", {}).get("subscore_out_of_200", 0)
    mme_e_a = mme_a.get("summary", {}).get("subtasks", {}).get("existence", {}).get("subscore_out_of_200", 0)

    soft_unified = unified.get("summaries", {}).get("soft_alpha", {})
    card_fluency = soft_unified.get("fluency_f1_grounded", 0)

    # ---- Random null distribution summary ----
    null_deltas = [r["delta_chair_i_rel_pct"] for r in null.get("rows", [])]
    null_mean = sum(null_deltas) / max(len(null_deltas), 1)

    # ---- HTML ----
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Expert-Routing as a Hallucination Signal — project dashboard</title>
<style>
*{{box-sizing:border-box}}
body{{font-family:Arial,Helvetica,sans-serif;margin:0;background:#f6f7fb;color:#222}}
.wrap{{max-width:1300px;margin:0 auto;padding:24px}}
.banner{{background:linear-gradient(135deg,#1c1c2e 0%,#2d3a5e 100%);color:white;padding:32px;border-radius:8px;margin-bottom:18px}}
.banner h1{{margin:0 0 6px 0;font-size:1.8em}}
.banner .sub{{color:#bbbbcc;font-size:1em}}
.banner .meta{{color:#dddddd;font-size:0.85em;margin-top:14px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}}
.card{{background:white;padding:16px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,0.06)}}
.card .label{{font-size:0.78em;color:#666;text-transform:uppercase;letter-spacing:0.05em}}
.card .value{{font-size:1.6em;font-weight:bold;margin:6px 0;color:#1c1c2e}}
.card .ci{{font-size:0.8em;color:#888}}
.card.ok{{border-left:4px solid #27ae60}}
.card.note{{border-left:4px solid #3498db}}
.card.cost{{border-left:4px solid #e67e22}}
.section{{background:white;padding:20px;border-radius:8px;margin:14px 0;box-shadow:0 1px 3px rgba(0,0,0,0.06)}}
.section h2{{margin:0 0 12px 0;font-size:1.2em;color:#1c1c2e}}
.fig-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}}
.fig{{background:#fafafa;padding:10px;border-radius:6px;border:1px solid #eee;text-align:center}}
.fig img{{max-width:100%;height:auto;border-radius:4px;background:white}}
.fig .cap{{font-size:0.85em;color:#666;margin-top:6px}}
.fig .src{{font-size:0.7em;color:#999;margin-top:2px;font-family:monospace}}
.btnrow{{display:flex;gap:10px;flex-wrap:wrap}}
.btn{{display:inline-block;padding:14px 18px;background:#1c1c2e;color:white;text-decoration:none;border-radius:6px;font-weight:bold;font-size:0.95em}}
.btn:hover{{background:#2d3a5e}}
.btn.alt{{background:#3498db}}
.btn.alt:hover{{background:#2980b9}}
.btn .sub{{display:block;font-size:0.78em;font-weight:normal;color:#bbbbcc;margin-top:2px}}
table.tab{{width:100%;border-collapse:collapse;margin-top:8px;font-size:0.92em}}
table.tab th, table.tab td{{padding:6px 10px;border-bottom:1px solid #eee;text-align:left}}
table.tab th{{background:#f0f3f7;color:#444}}
.repro pre{{background:#f4f4f8;padding:14px;border-radius:6px;font-size:0.85em;overflow-x:auto}}
footer{{margin-top:24px;padding-top:14px;border-top:1px solid #ddd;color:#666;font-size:0.85em}}
</style>
</head>
<body>
<div class="wrap">

<!-- BANNER -->
<div class="banner">
  <h1>Expert-Routing as a Hallucination Signal</h1>
  <div class="sub">Mechanistic Probing of MoE Vision-Language Models</div>
  <div class="meta">
    Sabbir Ahmed · Diego Djordjevic · CS 6384 Computer Vision · UT Dallas · Spring 2026 ·
    Models: MoE-LLaVA-StableLM-1.6B-4e + MoE-LLaVA-Phi2-2.7B-4e ·
    Data: COCO val2014 (500 imgs) + MME-Hallucination (240 image-Qs)
  </div>
</div>

<!-- HEADLINE CARDS -->
<div class="cards">
  <div class="card ok">
    <div class="label">Probe AUROC (logits, LightGBM)</div>
    <div class="value">{card_lgbm_auroc:.3f}</div>
    <div class="ci">routing carries hallucination signal</div>
  </div>
  <div class="card ok">
    <div class="label">Δ CHAIR-i, soft α=0.3 (separately-baselined)</div>
    <div class="value" style="color:#27ae60">{card_alpha_delta:+.1f}%</div>
    <div class="ci">95% CI {_ci_str(card_alpha_ci)} · McNemar p={card_alpha_p:.3f}</div>
  </div>
  <div class="card ok">
    <div class="label">Δ CHAIR-i, probe-conditional (unified)</div>
    <div class="value" style="color:#27ae60">{card_pc_delta:+.2f}%</div>
    <div class="ci">McNemar p={pc.get("mcnemar_p_two_sided", 1.0):.3f} (only sig in unified)</div>
  </div>
  <div class="card note">
    <div class="label">MME existence subscore</div>
    <div class="value">{mme_e_a:.0f} / 200</div>
    <div class="ci">+{mme_e_a - mme_e_b:.0f} pts from {mme_e_b:.0f} baseline</div>
  </div>
</div>

<!-- BIG NAVIGATION BUTTONS -->
<div class="section">
  <h2>Drill into the data</h2>
  <div class="btnrow">
    <a class="btn" href="before_after_v2.html">
      Per-caption viewer (4 primitives, 500 imgs)
      <span class="sub">unified-eval qualitative comparison · ~2.4 MB HTML</span>
    </a>
    <a class="btn alt" href="routing_trace.html">
      Per-token routing-probe trace
      <span class="sub">6 cherry-picked images · which tokens trigger suppression</span>
    </a>
    <a class="btn" href="before_after.html">
      Original alpha-sweep viewer (legacy)
      <span class="sub">soft α=0.3 only · 500 imgs · before our four-primitive eval</span>
    </a>
  </div>
</div>

<!-- FIGURES -->
<div class="section">
  <h2>Figures</h2>
  <div class="fig-grid">
    <div class="fig">
      <a href="primitive_target_grid.pdf"><img src="primitive_target_grid.png" alt="primitive × target heatmap"/></a>
      <div class="cap">Primitive × target ΔCHAIR-i — soft α-scale vs SAFEx hard mask, 4 target sets</div>
      <div class="src">scripts/21_primitive_target_grid.py</div>
    </div>
    <div class="fig">
      <a href="null_distribution.pdf"><img src="null_distribution.png" alt="random null distribution"/></a>
      <div class="cap">SES targets are statistically distinct from random 3-expert sets — 5 random nulls vs SES, 95% CIs</div>
      <div class="src">scripts/41_null_distribution_figure.py</div>
    </div>
    <div class="fig">
      <a href="ses_heatmap.pdf"><img src="ses_heatmap.png" alt="SES heatmap"/></a>
      <div class="cap">Bootstrap-π heatmap on both MoE-LLaVA variants — Layer 4 hits in both</div>
      <div class="src">scripts/42_ses_heatmap.py</div>
    </div>
    <div class="fig">
      <a href="two_model_results.pdf"><img src="two_model_results.png" alt="two-model results"/></a>
      <div class="cap">Cross-model comparison: StableLM vs Phi2 on CHAIR-i and MME existence</div>
      <div class="src">scripts/24_two_model_results_figure.py</div>
    </div>
    <div class="fig">
      <a href="expert_dossier.pdf"><img src="expert_dossier.png" alt="expert dossier"/></a>
      <div class="cap">Functional dossier — top-routed tokens for the three SES experts</div>
      <div class="src">scripts/14_dossier_figure.py</div>
    </div>
    <div class="fig">
      <a href="mask_bar.pdf"><img src="mask_bar.png" alt="mask sweep"/></a>
      <div class="cap">Hard-mask sweep — single-target ablation × SAFEx full mask</div>
      <div class="src">scripts/15_mask_visualize.py</div>
    </div>
  </div>
</div>

<!-- KEY NUMBERS TABLE -->
<div class="section">
  <h2>Same-baseline unified primitive eval (Table 7f from REPORT.md)</h2>
  <p style="color:#555;font-size:0.9em">All four primitives run in one process over the same 500 COCO val2014 images, sharing one baseline (CHAIR-i = 0.0691). Source: <code>results/unified_primitive/summary.json</code>.</p>
  <table class="tab">
    <tr><th>Primitive</th><th>Δ CHAIR-i</th><th>n_fixed / n_broken</th><th>McNemar p</th><th>Fluency F1</th></tr>
    {''.join(
        f"<tr><td>{('<b>★ ' + k + '</b>') if k == 'probe_conditional' else k}</td>"
        f"<td style='color:{'#27ae60' if v.get('delta_chair_i_rel_pct', 0) < 0 else '#e74c3c'};font-weight:bold'>{v.get('delta_chair_i_rel_pct', 0):+.2f}%</td>"
        f"<td>{v.get('n_fixed', 0)} / {v.get('n_broken', 0)}</td>"
        f"<td>{v.get('mcnemar_p_two_sided', '—'):.3f}" if isinstance(v.get('mcnemar_p_two_sided'), (int, float)) else "<td>—"
        f"</td><td>{v.get('fluency_f1_grounded', 0):.3f}</td></tr>"
        for k, v in unified.get('summaries', {}).items()
    )}
  </table>
</div>

<!-- REPRODUCE -->
<div class="section repro">
  <h2>Reproduce the headline numbers</h2>
  <pre># 1. Run the unified primitive eval (probe-cond is the new headline)
python scripts/dgx_run.py --cmd "
PYTHONPATH=. python scripts/30_unified_primitive_eval.py \\
  --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \\
  --captions_json results/captions/captions.json \\
  --stability_json results/probe/stability.json \\
  --probe_inference_npz results/probe/probe_inference.npz \\
  --n_images 500 \\
  --output_dir results/unified_primitive \\
  --alpha 0.3 --threshold 0.5"

# 2. Bootstrap CIs on every primitive
for f in results/unified_primitive/conds/*.json; do
  PYTHONPATH=. python scripts/29_bootstrap_ci.py --input "$f"
done

# 3. Re-render this dashboard
PYTHONPATH=. python scripts/44_dashboard_html.py</pre>
</div>

<!-- DOCS -->
<div class="section">
  <h2>Documentation</h2>
  <ul>
    <li><b>Lab notebook (append-only):</b> <code><a href="../../docs/AUDIT.md">docs/AUDIT.md</a></code> — every experiment, every number, every anomaly</li>
    <li><b>Formal paper:</b> <code><a href="../../docs/REPORT.md">docs/REPORT.md</a></code> — CVPR-style 8 sections + tables with bootstrap CIs</li>
    <li><b>Q&amp;A blog:</b> <code><a href="../../docs/BLOG.md">docs/BLOG.md</a></code> — every reviewer-style question, with reproduction commands</li>
    <li><b>External critique:</b> <code><a href="../../feedback.md">feedback.md</a></code> — Codex's Codex-mode review of the project</li>
  </ul>
</div>

<footer>
  Generated by <code>scripts/44_dashboard_html.py</code> from on-disk JSONs.
  All numbers traceable to <code>results/*/*.json</code>.
</footer>

</div>
</body></html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[viz5] wrote {out_path}  ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
