#!/usr/bin/env python
# scripts/27_logit_shift_eval.py
"""
End-to-end evaluation of the logit-shift intervention.

Mirrors scripts/08_alpha_sweep.py at a single delta value (no sweep), so the
output JSON has the same shape as the existing alpha_sweep results and can be
plotted/compared directly.

Pipeline per image:
  1. baseline caption  (no intervention)
  2. intervention caption  (logit-shift on SES targets)
  3. CHAIR-i, CHAIR-s, fluency F1 (per-image labels)

Smoke mode (--n_images small) is for the "verify in first few minutes" pass.

Outputs:
  results/logit_shift/delta_{delta}.json    per-image records + summary row
"""
import argparse
import json
import math
from pathlib import Path

from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.logit_shifter import ExpertLogitShifter, alpha_to_delta
from src.eval.bertscore_proxy import fluency_f1


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def _label(caption, gt_objects, labeler):
    """Per-image labels via positional CHAIR (duplicates counted)."""
    tokens = caption.split()
    chair_i = labeler.compute_chair_i_positional(tokens, gt_objects)
    chair_s = labeler.compute_chair_s_positional(tokens, gt_objects)
    labels = labeler.label_tokens(tokens, gt_objects)        # dict, for HTML viz
    hal = [t for t, l in labels.items() if l == "hallucinated"]
    return chair_i, chair_s, labels, hal


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--stability_json", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--delta", type=float, default=None,
                   help="Logit shift magnitude. If omitted, derived from --alpha.")
    p.add_argument("--alpha", type=float, default=0.3,
                   help="Used only if --delta is omitted; delta = -ln(alpha).")
    p.add_argument("--targets_override", nargs="*", type=int, default=None)
    return p.parse_args()


def _resolve_targets(stability):
    ses = stability.get("ses_significant") or []
    if ses:
        return [int(e["flat_idx"]) for e in ses], "ses_significant"
    top = stability.get("top_hallucination_experts") or []
    if not top:
        raise RuntimeError("stability.json has no SES or HAS targets")
    return [int(e["flat_idx"]) for e in top[:3]], "top_hallucination_experts[:3]"


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.delta is None:
        args.delta = alpha_to_delta(args.alpha)
    print(f"[logit-shift] delta={args.delta:.4f}  (equivalent alpha=exp(-delta)={math.exp(-args.delta):.4f})")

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
    print(f"[logit-shift] targets ({src}): {targets}  n_experts={n_experts}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    # --- baseline ---
    print(f"[logit-shift] phase 1: baseline captions on {len(records)} images")
    baselines = {}
    for rec in tqdm(records, desc="baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        baselines[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }

    # --- intervention ---
    print(f"[logit-shift] phase 2: intervention captions (delta={args.delta:.3f})")
    shifter = ExpertLogitShifter(targets, delta=args.delta, n_experts=n_experts)
    shifter.register_on_model(model.model)
    per_image = []
    try:
        for rec in tqdm(records, desc=f"delta={args.delta:.2f}"):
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
        shifter.remove()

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

    summary = {
        "delta": args.delta,
        "alpha_equivalent": math.exp(-args.delta),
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
        "targets": targets,
        "target_source": src,
    }

    out_path = Path(args.output_dir) / f"delta_{args.delta:.3f}.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_image": per_image}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n[logit-shift] saved -> {out_path}")


if __name__ == "__main__":
    main()
