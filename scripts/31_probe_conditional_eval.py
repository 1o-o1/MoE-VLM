#!/usr/bin/env python
# scripts/31_probe_conditional_eval.py
"""
Probe-conditional α-scale intervention end-to-end eval.

Same shape as scripts/27_logit_shift_eval.py: baseline + intervention on the
same N images, same prompt, then CHAIR-i / CHAIR-s / fluency F1 / fix-break.

Smoke mode (--n_images small) lets you verify the probe loads, the threshold
fires, and caption_diff_rate is sane (expect lower than blanket α=0.3 because
many tokens won't trigger).

Usage (smoke):
  PYTHONPATH=. python scripts/31_probe_conditional_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --probe_inference_npz results/probe/probe_inference.npz \
    --n_images 10 \
    --output_dir results/probe_conditional_smoke \
    --alpha 0.3 \
    --threshold 0.5
"""
import argparse
import json
from pathlib import Path

from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.probe_conditional_scaler import ProbeConditionalScaler
from src.eval.bertscore_proxy import fluency_f1


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def _label(caption, gt_objects, labeler):
    """Per-image labels via positional CHAIR (duplicates counted)."""
    tokens = caption.split()
    chair_i = labeler.compute_chair_i_positional(tokens, gt_objects)
    chair_s = labeler.compute_chair_s_positional(tokens, gt_objects)
    labels = labeler.label_tokens(tokens, gt_objects)
    hal = [t for t, l in labels.items() if l == "hallucinated"]
    return chair_i, chair_s, labels, hal


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--stability_json", required=True)
    p.add_argument("--probe_inference_npz", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Probability threshold above which to fire α-scale.")
    p.add_argument("--targets_override", nargs="*", type=int, default=None)
    return p.parse_args()


def _resolve_targets(stability):
    # Prefer the new explicit fields; fall back to the legacy ses_significant
    # for older stability.json files.
    if "target_set" in stability and stability["target_set"]:
        return [int(e["flat_idx"]) for e in stability["target_set"]], "target_set"
    ses = stability.get("ses_significant") or []
    if ses:
        return [int(e["flat_idx"]) for e in ses], "ses_significant"
    top = stability.get("top_hallucination_experts") or []
    if not top:
        raise RuntimeError("stability.json has no target_set / ses_significant / top_hallucination_experts")
    return [int(e["flat_idx"]) for e in top[:3]], "top_hallucination_experts[:3]"


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        all_records = json.load(f)["results"]
    records = all_records[: args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    if args.targets_override:
        targets = sorted(int(t) for t in args.targets_override)
        src = f"targets_override={targets}"
    else:
        targets, src = _resolve_targets(stability)
    n_experts = int(stability.get("n_experts", 4))

    print(f"[probe-cond] alpha={args.alpha}  threshold={args.threshold}  "
          f"targets ({src}): {targets}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    # --- baseline ---
    print(f"[probe-cond] phase 1: baseline captions on {len(records)} images")
    baselines = {}
    for rec in tqdm(records, desc="baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        baselines[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }

    # --- intervention ---
    print(f"[probe-cond] phase 2: intervention captions "
          f"(probe-conditional α={args.alpha}, threshold={args.threshold})")
    scaler = ProbeConditionalScaler(
        target_expert_flat_indices=targets,
        scale_factor=args.alpha,
        probe_inference_npz=args.probe_inference_npz,
        threshold=args.threshold,
        n_experts=n_experts,
    )
    scaler.register_on_model(model.model)
    per_image = []
    try:
        for rec in tqdm(records, desc=f"probe-cond α={args.alpha}"):
            cap = model.generate(rec["image_path"], PROMPT)
            ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
            b = baselines[rec["image_id"]]
            per_image.append({
                "image_id": rec["image_id"],
                "image_path": rec["image_path"],
                "gt_objects": rec["gt_objects"],
                "baseline": b,
                "intervention": {
                    "caption": cap, "chair_i": ci, "chair_s": cs,
                    "token_labels": labels, "hallucinated_tokens": hal,
                },
                "delta_chair_i": b["chair_i"] - ci,
            })
    finally:
        scaler.remove()

    # --- fluency on grounded subset ---
    grounded = [p for p in per_image
                if p["baseline"]["chair_i"] == 0 and p["baseline"]["chair_s"] == 0]
    if grounded:
        f1s = fluency_f1(
            [p["intervention"]["caption"] for p in grounded],
            [p["baseline"]["caption"]    for p in grounded],
        )
        fluency_mean = sum(f1s) / len(f1s)
    else:
        fluency_mean = 0.0

    ci_b = [p["baseline"]["chair_i"]      for p in per_image]
    ci_i = [p["intervention"]["chair_i"]  for p in per_image]
    cs_b = [p["baseline"]["chair_s"]      for p in per_image]
    cs_i = [p["intervention"]["chair_s"]  for p in per_image]

    diff_count = sum(1 for p in per_image
                     if p["baseline"]["caption"] != p["intervention"]["caption"])

    summary = {
        "alpha": args.alpha,
        "threshold": args.threshold,
        "primitive": "probe_conditional_combine_alpha",
        "n_images": len(per_image),
        "baseline_chair_i": sum(ci_b) / len(ci_b) if ci_b else 0,
        "intervention_chair_i": sum(ci_i) / len(ci_i) if ci_i else 0,
        "baseline_chair_s": sum(cs_b) / len(cs_b) if cs_b else 0,
        "intervention_chair_s": sum(cs_i) / len(cs_i) if cs_i else 0,
        "fluency_f1_grounded": fluency_mean,
        "n_grounded_for_fluency": len(grounded),
        "n_fixed":  sum(1 for p in per_image
                        if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0),
        "n_broken": sum(1 for p in per_image
                        if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0),
        "caption_diff_count": diff_count,
        "caption_diff_rate": diff_count / len(per_image) if per_image else 0.0,
        "targets": targets,
        "target_source": src,
    }

    out_path = Path(args.output_dir) / f"alpha_{args.alpha}_thr_{args.threshold}.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_image": per_image}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n[probe-cond] saved -> {out_path}")


if __name__ == "__main__":
    main()
