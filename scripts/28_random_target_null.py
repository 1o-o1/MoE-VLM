#!/usr/bin/env python
# scripts/28_random_target_null.py
"""
Random-expert null control for the SES target set.

Reviewer attack the paper must counter (Codex feedback.md P0 #5):
  "Any three experts might reduce hallucination — your SES targets aren't special."

We run α=0.3 soft-scale on a fixed set of randomly-chosen 3-expert sets, on
the same 500 COCO val2014 images, then compare the null distribution of
ΔCHAIR-i against the SES result.

Two match modes:
  --match_mode any           : sample uniformly over all expert cells, excluding {4,17,47}.
  --match_mode same_layers   : pick 1 random expert from each of L1, L4, L11 (the SES layers),
                               excluding the SES experts themselves. Tests whether the LAYER
                               choice matters or whether ANY cell at those layers works.

Efficiency: load the model and run baseline ONCE. Then for each random set,
register/unregister an ExpertLogitScaler and run intervention on the same 500
images. Total wall-clock: 25 min baseline + ~25 min × n_random.

Usage (smoke):
  PYTHONPATH=. python scripts/28_random_target_null.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --n_images 10 --n_random 1 --match_mode any \
    --output_dir results/random_null_smoke

Usage (full):
  PYTHONPATH=. python scripts/28_random_target_null.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --stability_json results/probe/stability.json \
    --n_images 500 --n_random 8 --match_mode any \
    --output_dir results/random_null
"""
import argparse
import json
import random
from pathlib import Path

from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.logit_scaler import ExpertLogitScaler
from src.eval.bertscore_proxy import fluency_f1


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def _label(caption, gt_objects, labeler):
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
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--n_random", type=int, default=8,
                   help="Number of random 3-expert sets to evaluate.")
    p.add_argument("--match_mode", choices=["any", "same_layers"], default="any")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _resolve_ses_targets(stability):
    if "target_set" in stability and stability["target_set"]:
        return [int(e["flat_idx"]) for e in stability["target_set"]]
    if stability.get("ses_significant"):
        return [int(e["flat_idx"]) for e in stability["ses_significant"]]
    return [int(e["flat_idx"]) for e in stability.get("top_hallucination_experts", [])[:3]]


def _sample_random_set(rng: random.Random, ses: list[int],
                       n_layers: int, n_experts: int,
                       mode: str) -> list[int]:
    """Sample a 3-expert set excluding the SES set, per `mode`."""
    ses = set(ses)
    n_total = n_layers * n_experts
    if mode == "any":
        candidates = [i for i in range(n_total) if i not in ses]
        return sorted(rng.sample(candidates, k=3))
    if mode == "same_layers":
        # Layers used by SES targets
        ses_layers = {fi // n_experts for fi in ses}
        if len(ses_layers) < 3:
            # Fallback: if SES doesn't span 3 layers, use first 3 unique layers
            ses_layers = sorted(ses_layers)[:3]
        else:
            ses_layers = sorted(ses_layers)
        out = []
        for L in ses_layers:
            cells = [L * n_experts + e for e in range(n_experts)
                     if (L * n_experts + e) not in ses]
            if not cells:
                continue
            out.append(rng.choice(cells))
        return sorted(out)
    raise ValueError(f"unknown match_mode: {mode}")


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        all_records = json.load(f)["results"]
    records = all_records[: args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    ses_targets = _resolve_ses_targets(stability)
    n_experts = int(stability.get("n_experts", 4))
    n_layers = int(stability.get("n_layers", 12))
    print(f"[null] SES (excluded): {ses_targets}  n_layers={n_layers} n_experts={n_experts}")
    print(f"[null] match_mode={args.match_mode}  n_random={args.n_random}  alpha={args.alpha}")

    rng = random.Random(args.seed)
    random_sets = [
        _sample_random_set(rng, ses_targets, n_layers, n_experts, args.match_mode)
        for _ in range(args.n_random)
    ]
    print(f"[null] random sets: {random_sets}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    # --- baseline (run ONCE, reused for all random sets) ---
    print(f"[null] phase 1: baseline on {len(records)} images")
    baselines = {}
    for rec in tqdm(records, desc="baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        baselines[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }
    base_chair_i = sum(b["chair_i"] for b in baselines.values()) / len(baselines)

    summary_rows = []
    for set_idx, target_set in enumerate(random_sets):
        print(f"\n[null] === random set {set_idx+1}/{len(random_sets)}: {target_set} ===")
        scaler = ExpertLogitScaler(target_set, scale_factor=args.alpha,
                                   n_experts=n_experts)
        hooks = scaler.register_on_model(model.model)
        per_image = []
        try:
            for rec in tqdm(records, desc=f"set {target_set}"):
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
            for h in hooks:
                h.remove()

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
        rel_pct = (sum(ci_i)/len(ci_i) - sum(ci_b)/len(ci_b)) / (sum(ci_b)/len(ci_b)) * 100.0 \
                  if sum(ci_b) > 0 else 0.0

        row = {
            "target_set": target_set,
            "match_mode": args.match_mode,
            "set_idx": set_idx,
            "alpha": args.alpha,
            "n_images": len(per_image),
            "baseline_chair_i":     sum(ci_b) / len(ci_b),
            "intervention_chair_i": sum(ci_i) / len(ci_i),
            "delta_chair_i_rel_pct": rel_pct,
            "baseline_chair_s":     sum(cs_b) / len(cs_b),
            "intervention_chair_s": sum(cs_i) / len(cs_i),
            "fluency_f1_grounded": fluency_mean,
            "n_fixed":  sum(1 for p in per_image
                            if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0),
            "n_broken": sum(1 for p in per_image
                            if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0),
        }
        summary_rows.append(row)
        # Per-set per_image JSON
        with open(Path(args.output_dir) / f"set_{set_idx:02d}.json", "w") as f:
            json.dump({"summary": row, "per_image": per_image}, f, indent=2)
        print(json.dumps(row, indent=2))

    summary = {
        "match_mode": args.match_mode,
        "n_random": args.n_random,
        "n_images": args.n_images,
        "alpha": args.alpha,
        "ses_targets_excluded": ses_targets,
        "baseline_chair_i_global": base_chair_i,
        "rows": summary_rows,
    }
    if summary_rows:
        deltas = [r["delta_chair_i_rel_pct"] for r in summary_rows]
        summary["delta_chair_i_rel_pct_mean"] = sum(deltas) / len(deltas)
        summary["delta_chair_i_rel_pct_min"]  = min(deltas)
        summary["delta_chair_i_rel_pct_max"]  = max(deltas)

    out_path = Path(args.output_dir) / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[null] saved -> {out_path}")


if __name__ == "__main__":
    main()
