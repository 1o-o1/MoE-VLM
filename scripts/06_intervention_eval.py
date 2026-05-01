#!/usr/bin/env python
# scripts/06_intervention_eval.py
"""
Compare CHAIRi with vs. without expert logit scaling.
Saves BOTH aggregate results AND per-image before/after records so we can
surface qualitative examples of fixed hallucinations.

Usage: python scripts/06_intervention_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --n_images 200 \
    --top_k_experts 10 \
    --scale_factor 0.3 \
    --output_dir results/intervention \
    [--focus_hallucinated]   # only evaluate images that were hallucinated at baseline
"""
import argparse, json
from pathlib import Path
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.coco_loader import COCOLoader
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.logit_scaler import ExpertLogitScaler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--stability_json", required=True)
    p.add_argument("--n_images", type=int, default=200)
    p.add_argument("--top_k_experts", type=int, default=10)
    p.add_argument("--scale_factor", type=float, default=0.3)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--focus_hallucinated", action="store_true",
                   help="Only evaluate images that were hallucinated at baseline (from captions_json).")
    return p.parse_args()


def _label_caption(caption: str, gt_objects, labeler: CHAIRLabeler):
    """Return (chair_i, token_labels dict, hallucinated_token_list).

    chair_i uses the positional labeler (counts repeated mentions). The dict
    `labels` is preserved for HTML viz and the hal_tokens list mirrors the
    pre-fix shape — duplicate tokens collapse there, but that's fine since
    that list is only used for display."""
    tokens = caption.split()
    chair_i = labeler.compute_chair_i_positional(tokens, gt_objects)
    labels = labeler.label_tokens(tokens, gt_objects)
    hal_tokens = [t for t, l in labels.items() if l == "hallucinated"]
    return chair_i, labels, hal_tokens


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        all_records = json.load(f)["results"]

    # Subset selection
    if args.focus_hallucinated:
        # Keep only images where baseline caption had >=1 hallucinated token.
        records = [r for r in all_records if r.get("chair_i", 0) > 0][:args.n_images]
        print(f"[focus_hallucinated] Selected {len(records)} images with baseline hallucinations.")
    else:
        records = all_records[:args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    # Prefer SES-significant experts (bootstrap-stable) when available; fall
    # back to raw HAS top-k for back-compat.
    if stability.get("ses_significant"):
        target_experts = [e["flat_idx"] for e in stability["ses_significant"][:args.top_k_experts]]
        src = "ses_significant" + (" (fallback top-3)" if stability.get("ses_fallback") else "")
    else:
        target_experts = [e["flat_idx"] for e in stability["top_hallucination_experts"][:args.top_k_experts]]
        src = "top_hallucination_experts"
    print(f"Target experts (flat idx, source={src}): {target_experts}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    PROMPT = "Please describe this image in one sentence, naming the objects you see."

    per_image = []

    # --- Baseline pass ---
    base_chair_i = []
    base_captions = {}
    for rec in tqdm(records, desc="Baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, labels, hal = _label_caption(cap, rec["gt_objects"], labeler)
        base_captions[rec["image_id"]] = (cap, ci, labels, hal)
        base_chair_i.append(ci)

    # --- Intervention pass ---
    scaler = ExpertLogitScaler(target_experts, args.scale_factor)
    hooks = scaler.register_on_model(model.model)
    int_chair_i = []
    for rec in tqdm(records, desc="Intervention"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, labels, hal = _label_caption(cap, rec["gt_objects"], labeler)
        base_cap, base_ci, base_labels, base_hal = base_captions[rec["image_id"]]
        per_image.append({
            "image_id": rec["image_id"],
            "image_path": rec["image_path"],
            "gt_objects": rec["gt_objects"],
            "baseline": {
                "caption": base_cap,
                "chair_i": base_ci,
                "token_labels": base_labels,
                "hallucinated_tokens": base_hal,
            },
            "intervention": {
                "caption": cap,
                "chair_i": ci,
                "token_labels": labels,
                "hallucinated_tokens": hal,
            },
            "delta_chair_i": base_ci - ci,   # positive = improvement
        })
        int_chair_i.append(ci)
    for h in hooks:
        h.remove()

    # --- Aggregate summary ---
    fixed = sum(1 for p in per_image if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0)
    broken = sum(1 for p in per_image if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0)
    improved = sum(1 for p in per_image if p["delta_chair_i"] > 0)
    worsened = sum(1 for p in per_image if p["delta_chair_i"] < 0)

    results = {
        "baseline_mean_chair_i": sum(base_chair_i) / len(base_chair_i),
        "intervention_mean_chair_i": sum(int_chair_i) / len(int_chair_i),
        "scale_factor": args.scale_factor,
        "target_experts": target_experts,
        "n_images": len(records),
        "focus_hallucinated": bool(args.focus_hallucinated),
        "n_fixed": fixed,        # baseline had hallucination, intervention is clean
        "n_broken": broken,      # intervention introduced a new hallucination
        "n_improved": improved,  # strictly lower CHAIRi
        "n_worsened": worsened,  # strictly higher CHAIRi
    }
    print(json.dumps(results, indent=2))

    with open(Path(args.output_dir) / "intervention_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(Path(args.output_dir) / "per_image_records.json", "w") as f:
        json.dump(per_image, f, indent=2)

    print(f"\nSaved {len(per_image)} per-image records to per_image_records.json")
    print(f"Fixed: {fixed}  Broken: {broken}  Improved: {improved}  Worsened: {worsened}")


if __name__ == "__main__":
    main()
