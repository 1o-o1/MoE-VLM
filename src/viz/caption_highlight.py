# src/viz/caption_highlight.py
"""
Generate HTML highlighting hallucinated tokens in red and grounded tokens in green.
"""
from pathlib import Path


def highlight_caption_html(
    caption: str,
    token_labels: dict[str, str],
    image_path: str = "",
    gt_objects: list[str] = None,
) -> str:
    """
    Returns an HTML snippet with highlighted tokens.
    token_labels: {token: "hallucinated" | "grounded" | "neutral"}
    """
    gt_objects = gt_objects or []
    highlighted = []
    for word in caption.split():
        clean = word.strip(".,!?;:")
        label = token_labels.get(clean, "neutral")
        if label == "hallucinated":
            highlighted.append(
                f'<span style="background:#ff6b6b;font-weight:bold;padding:1px 3px;border-radius:2px">{word}</span>'
            )
        elif label == "grounded":
            highlighted.append(
                f'<span style="background:#a8e6cf;padding:1px 3px;border-radius:2px">{word}</span>'
            )
        else:
            highlighted.append(word)
    caption_html = " ".join(highlighted)
    gt_str = ", ".join(sorted(gt_objects))
    img_html = f'<img src="{image_path}" style="max-width:200px;max-height:150px"/>' if image_path else ""
    return f"""
<div style="display:flex;gap:16px;align-items:flex-start;border:1px solid #ddd;padding:8px;margin:4px 0;border-radius:4px">
  {img_html}
  <div>
    <p style="margin:0 0 4px 0">{caption_html}</p>
    <p style="margin:0;font-size:0.8em;color:#666">GT: {gt_str}</p>
  </div>
</div>"""


def write_html_report(
    records: list[dict],
    output_path: str,
    avg_chair_i: float = 0.0,
    title: str = "MoE-LLaVA Hallucination Visualization",
) -> None:
    """
    Write full HTML report for a list of caption records.
    Each record must have: caption, token_labels, image_path, gt_objects.
    """
    rows = []
    for rec in records:
        rows.append(highlight_caption_html(
            caption=rec.get("caption", ""),
            token_labels=rec.get("token_labels", {}),
            image_path=rec.get("image_path", ""),
            gt_objects=rec.get("gt_objects", []),
        ))

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>{title}</title>
<style>
body{{font-family:Arial,sans-serif;margin:20px;max-width:1200px}}
.legend span{{display:inline-block;padding:2px 8px;margin:2px;border-radius:3px}}
</style></head><body>
<h1>{title}</h1>
<p>Mean CHAIRi = <strong>{avg_chair_i:.4f}</strong> over {len(records)} images</p>
<div class="legend">
  <span style="background:#ff6b6b">Hallucinated</span>
  <span style="background:#a8e6cf">Grounded</span>
  <span style="background:#fff;border:1px solid #ccc">Neutral</span>
</div>
{"".join(rows)}
</body></html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML report saved to {output_path}")


def _highlight_tokens(caption: str, token_labels: dict) -> str:
    out = []
    for word in caption.split():
        clean = word.strip(".,!?;:")
        label = token_labels.get(word) or token_labels.get(clean, "neutral")
        if label == "hallucinated":
            out.append(f'<span style="background:#ff6b6b;font-weight:bold;padding:1px 3px;border-radius:2px">{word}</span>')
        elif label == "grounded":
            out.append(f'<span style="background:#a8e6cf;padding:1px 3px;border-radius:2px">{word}</span>')
        else:
            out.append(word)
    return " ".join(out)


def write_before_after_html(
    per_image_records: list[dict],
    output_path: str,
    results_summary: dict,
    title: str = "Expert Suppression: Before vs. After",
    images_as_data_uri: bool = False,
    local_image_root: str = None,
) -> None:
    """
    Render a side-by-side before/after report.
    per_image_records: list of dicts with keys image_id, image_path, gt_objects,
                      baseline{caption,token_labels,chair_i,hallucinated_tokens},
                      intervention{...}, delta_chair_i.
    """
    from pathlib import Path
    import base64, mimetypes

    # Sort: fixed hallucinations first (biggest positive delta), then improved, then unchanged, then worsened
    def sort_key(rec):
        base_ci = rec["baseline"]["chair_i"]
        int_ci = rec["intervention"]["chair_i"]
        # Priority: fixed (base>0, int==0) → reduced → same → worsened
        if base_ci > 0 and int_ci == 0:
            return (0, -base_ci)      # fully fixed, biggest fix first
        if rec["delta_chair_i"] > 0:
            return (1, -rec["delta_chair_i"])
        if rec["delta_chair_i"] == 0:
            return (2, -base_ci)
        return (3, rec["delta_chair_i"])

    recs_sorted = sorted(per_image_records, key=sort_key)

    def img_tag(image_path: str) -> str:
        if images_as_data_uri:
            try:
                p = image_path
                if local_image_root:
                    p = str(Path(local_image_root) / Path(image_path).name)
                mime = mimetypes.guess_type(p)[0] or "image/jpeg"
                with open(p, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                return f'<img src="data:{mime};base64,{b64}" style="max-width:280px;max-height:210px;border-radius:4px"/>'
            except Exception:
                pass
        return f'<img src="{image_path}" style="max-width:280px;max-height:210px;border-radius:4px"/>'

    rows = []
    for rec in recs_sorted:
        base = rec["baseline"]
        inter = rec["intervention"]
        base_ci = base["chair_i"]
        int_ci = inter["chair_i"]
        delta = rec["delta_chair_i"]

        if base_ci > 0 and int_ci == 0:
            tag, tag_color = "FIXED", "#2ecc71"
        elif delta > 0:
            tag, tag_color = "IMPROVED", "#3498db"
        elif delta == 0 and base_ci == 0:
            tag, tag_color = "CLEAN→CLEAN", "#95a5a6"
        elif delta == 0:
            tag, tag_color = "UNCHANGED", "#f39c12"
        else:
            tag, tag_color = "REGRESSED", "#e74c3c"

        gt_str = ", ".join(sorted(rec["gt_objects"]))
        row = f"""
<div style="border:1px solid #ddd;border-radius:6px;padding:12px;margin:10px 0;background:#fafafa">
  <div style="display:flex;align-items:flex-start;gap:16px">
    {img_tag(rec["image_path"])}
    <div style="flex:1">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
        <span style="background:{tag_color};color:white;padding:3px 10px;border-radius:10px;font-size:0.85em;font-weight:bold">{tag}</span>
        <span style="color:#666;font-size:0.9em">img_id={rec["image_id"]}</span>
        <span style="color:#666;font-size:0.9em">Δ CHAIRi = {delta:+.3f}</span>
      </div>
      <table style="width:100%;border-collapse:collapse">
        <tr>
          <td style="width:50%;vertical-align:top;padding:6px;border-right:1px solid #ddd">
            <div style="font-size:0.8em;color:#e74c3c;font-weight:bold">BASELINE  (CHAIRi={base_ci:.2f})</div>
            <div style="margin-top:4px">{_highlight_tokens(base["caption"], base["token_labels"])}</div>
          </td>
          <td style="width:50%;vertical-align:top;padding:6px">
            <div style="font-size:0.8em;color:#2ecc71;font-weight:bold">INTERVENTION  (CHAIRi={int_ci:.2f})</div>
            <div style="margin-top:4px">{_highlight_tokens(inter["caption"], inter["token_labels"])}</div>
          </td>
        </tr>
      </table>
      <p style="margin:6px 0 0 0;font-size:0.8em;color:#666">GT objects: {gt_str}</p>
    </div>
  </div>
</div>"""
        rows.append(row)

    # Summary block
    tgt = results_summary.get("target_experts", [])
    summary = f"""
<div style="background:#ecf0f1;border-radius:6px;padding:14px;margin-bottom:14px">
  <h2 style="margin:0 0 8px 0">Summary</h2>
  <p style="margin:2px 0"><b>Baseline mean CHAIRi:</b> {results_summary.get('baseline_mean_chair_i', 0):.4f}</p>
  <p style="margin:2px 0"><b>Intervention mean CHAIRi:</b> {results_summary.get('intervention_mean_chair_i', 0):.4f}</p>
  <p style="margin:2px 0"><b>Scale factor:</b> {results_summary.get('scale_factor', 0)}</p>
  <p style="margin:2px 0"><b>Suppressed experts (flat_idx):</b> {tgt}</p>
  <p style="margin:2px 0"><b>N images:</b> {results_summary.get('n_images', len(per_image_records))}</p>
  <p style="margin:2px 0"><b>Fixed (hallucinated → clean):</b> <span style="color:#2ecc71;font-weight:bold">{results_summary.get('n_fixed', 0)}</span> &nbsp;|&nbsp;
     <b>Broken (clean → hallucinated):</b> <span style="color:#e74c3c;font-weight:bold">{results_summary.get('n_broken', 0)}</span> &nbsp;|&nbsp;
     <b>Improved:</b> {results_summary.get('n_improved', 0)} &nbsp;|&nbsp;
     <b>Worsened:</b> {results_summary.get('n_worsened', 0)}</p>
</div>
"""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:Arial,sans-serif;margin:20px;max-width:1400px}}
h1{{margin-bottom:4px}}
.legend span{{display:inline-block;padding:2px 8px;margin:2px;border-radius:3px;font-size:0.85em}}
</style></head><body>
<h1>{title}</h1>
<div class="legend">
  <span style="background:#ff6b6b;color:white"><b>Hallucinated</b></span>
  <span style="background:#a8e6cf">Grounded</span>
  <span style="background:#fff;border:1px solid #ccc">Neutral</span>
</div>
{summary}
<p>Sorted: Fixed → Improved → Unchanged → Regressed</p>
{"".join(rows)}
</body></html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Before/after HTML saved to {output_path}")
