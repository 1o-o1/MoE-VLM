#!/usr/bin/env python
# scripts/01_generate_captions.py
"""
Usage: python scripts/01_generate_captions.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --images_dir data/coco/val2014 \
    --annotations_path data/coco/annotations/instances_val2014.json \
    --n_images 500 \
    --output_dir results/captions \
    --html_output results/captions/visualizations.html
"""
import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from src.data.coco_loader import COCOLoader
from src.data.chair_labeler import CHAIRLabeler
from src.models.moe_llava_wrapper import MoELLaVAWrapper


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--annotations_path", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--html_output", required=True)
    return p.parse_args()


def make_html_row(image_path: str, caption: str, labeled: dict, gt_objects: list) -> str:
    """Build one table row: image | highlighted caption | GT objects."""
    highlighted = []
    for word in caption.split():
        clean = word.strip(".,!?;:")
        label = labeled.get(clean, "neutral")
        if label == "hallucinated":
            highlighted.append(f'<span style="background:#ff6b6b;font-weight:bold">{word}</span>')
        elif label == "grounded":
            highlighted.append(f'<span style="background:#a8e6cf">{word}</span>')
        else:
            highlighted.append(word)
    caption_html = " ".join(highlighted)
    gt_str = ", ".join(sorted(gt_objects))
    img_rel = os.path.relpath(image_path, start=os.path.dirname(os.path.abspath(__file__)) + "/..")
    return f"""
    <tr>
      <td><img src="{img_rel}" style="max-width:200px;max-height:150px"/></td>
      <td style="padding:8px">{caption_html}</td>
      <td style="padding:8px;font-size:0.85em">{gt_str}</td>
    </tr>"""


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading model...")
    model = MoELLaVAWrapper()
    model.load(args.model_path)

    loader = COCOLoader(args.images_dir, args.annotations_path)
    labeler = CHAIRLabeler()

    results = []
    html_rows = []
    total_chair_i = 0.0

    for idx in tqdm(range(min(args.n_images, len(loader))), desc="Generating captions"):
        sample = loader[idx]
        if not Path(sample["image_path"]).exists():
            continue

        caption = model.generate(sample["image_path"], PROMPT)
        tokens = caption.split()
        labeled = labeler.label_tokens(tokens, sample["gt_objects"])
        chair_i = labeler.compute_chair_i(tokens, sample["gt_objects"])
        total_chair_i += chair_i

        record = {
            "image_id": sample["image_id"],
            "image_path": sample["image_path"],
            "caption": caption,
            "gt_objects": sample["gt_objects"],
            "token_labels": labeled,
            "chair_i": chair_i,
        }
        results.append(record)

        if len(html_rows) < 100:
            html_rows.append(make_html_row(
                sample["image_path"], caption, labeled, sample["gt_objects"]
            ))

    avg_chair_i = total_chair_i / len(results) if results else 0.0
    print(f"\nGenerated {len(results)} captions. Mean CHAIRi = {avg_chair_i:.4f}")

    out_path = Path(args.output_dir) / "captions.json"
    with open(out_path, "w") as f:
        json.dump({"avg_chair_i": avg_chair_i, "results": results}, f, indent=2)
    print(f"Saved to {out_path}")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>MoE-LLaVA Caption Hallucination Visualization</title>
<style>
body{{font-family:Arial,sans-serif;margin:20px}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ddd;padding:8px;vertical-align:top}}
th{{background:#f2f2f2}}
.legend span{{display:inline-block;padding:2px 8px;margin:2px;border-radius:3px}}
</style></head><body>
<h1>MoE-LLaVA Hallucination Visualization</h1>
<p>Mean CHAIRi = <strong>{avg_chair_i:.4f}</strong> over {len(results)} images</p>
<div class="legend">
  <span style="background:#ff6b6b">Hallucinated</span>
  <span style="background:#a8e6cf">Grounded</span>
  <span style="background:#fff;border:1px solid #ccc">Neutral</span>
</div>
<table>
<thead><tr><th>Image</th><th>Generated Caption</th><th>GT Objects</th></tr></thead>
<tbody>{"".join(html_rows)}</tbody>
</table>
</body></html>"""

    with open(args.html_output, "w") as f:
        f.write(html)
    print(f"HTML visualization saved to {args.html_output}")


if __name__ == "__main__":
    main()
