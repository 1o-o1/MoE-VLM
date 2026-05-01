#!/usr/bin/env python
# scripts/30_unified_primitive_eval.py
"""
Unified primitive evaluation: run baseline, soft α, hard mask, logit shift,
and probe-conditional α in ONE PROCESS over the same 500 images.

Why: every prior cross-primitive comparison in this project was stitched
across separately-launched DGX runs, each of which re-loaded the model and
hit slightly different stochastic top-k / CUDA attention seeds. The
within-sweep baselines drifted from 0.0684 (alpha_sweep) to 0.0732
(mask_sweep). All Δ values were computed within-row, so the qualitative
finding survives drift, but a same-sweep comparison is much cleaner for
reviewers (Codex feedback.md P1 #14).

Output: results/unified_primitive/summary.json with one row per primitive,
all sharing the same baseline_chair_i column. Per-primitive per-image
records in conds/<primitive>.json for downstream bootstrap CI.

Wall clock: ~5 × 25 min = 2 hours on DGX Spark.
"""
import argparse
import json
import math
from pathlib import Path

from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.logit_scaler import ExpertLogitScaler
from src.intervention.expert_masker import ExpertMasker
from src.intervention.logit_shifter import ExpertLogitShifter, alpha_to_delta
from src.intervention.probe_conditional_scaler import ProbeConditionalScaler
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
    p.add_argument("--probe_inference_npz", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.3,
                   help="α for soft and probe-conditional primitives.")
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def _resolve_targets(stability):
    if "target_set" in stability and stability["target_set"]:
        return [int(e["flat_idx"]) for e in stability["target_set"]], "target_set"
    if stability.get("ses_significant"):
        return [int(e["flat_idx"]) for e in stability["ses_significant"]], "ses_significant"
    return [int(e["flat_idx"]) for e in stability.get("top_hallucination_experts", [])[:3]], "top3"


def _generate_set(model, records, labeler, label):
    out = {}
    for rec in tqdm(records, desc=label):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        out[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }
    return out


def _summarize(per_image, baseline_dict, condition_label):
    n = len(per_image)
    ci_b = [p["baseline"]["chair_i"]      for p in per_image]
    ci_i = [p["intervention"]["chair_i"]  for p in per_image]
    cs_b = [p["baseline"]["chair_s"]      for p in per_image]
    cs_i = [p["intervention"]["chair_s"]  for p in per_image]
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
    base_mean = sum(ci_b)/n if n else 0.0
    int_mean = sum(ci_i)/n if n else 0.0
    rel = (int_mean - base_mean)/base_mean*100.0 if base_mean > 0 else 0.0
    return {
        "condition": condition_label,
        "n_images": n,
        "baseline_chair_i":     base_mean,
        "intervention_chair_i": int_mean,
        "delta_chair_i_rel_pct": rel,
        "baseline_chair_s":     sum(cs_b)/n if n else 0.0,
        "intervention_chair_s": sum(cs_i)/n if n else 0.0,
        "fluency_f1_grounded": fluency_mean,
        "n_grounded_for_fluency": len(grounded),
        "n_fixed":  sum(1 for p in per_image
                        if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0),
        "n_broken": sum(1 for p in per_image
                        if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0),
        "caption_diff_count": sum(1 for p in per_image
                                  if p["baseline"]["caption"] != p["intervention"]["caption"]),
    }


def _to_per_image(records, baselines, intervention_dict):
    out = []
    for rec in records:
        b = baselines[rec["image_id"]]
        i = intervention_dict[rec["image_id"]]
        out.append({
            "image_id": rec["image_id"],
            "image_path": rec["image_path"],
            "gt_objects": rec["gt_objects"],
            "baseline":     b,
            "intervention": i,
            "delta_chair_i": b["chair_i"] - i["chair_i"],
        })
    return out


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    (out_dir / "conds").mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        records = json.load(f)["results"][: args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    targets, src = _resolve_targets(stability)
    n_experts = int(stability.get("n_experts", 4))
    delta = alpha_to_delta(args.alpha)
    print(f"[unified] targets ({src}): {targets}  alpha={args.alpha}  "
          f"delta(=−ln α)={delta:.3f}  n_images={len(records)}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    summaries = {}

    # ----- baseline (run ONCE) -----
    print("\n[unified] === baseline ===")
    baselines = _generate_set(model, records, labeler, "baseline")

    # ----- soft α -----
    print(f"\n[unified] === soft α={args.alpha} ===")
    s = ExpertLogitScaler(targets, scale_factor=args.alpha, n_experts=n_experts)
    hooks = s.register_on_model(model.model)
    try:
        ints = _generate_set(model, records, labeler, f"soft_alpha_{args.alpha}")
    finally:
        for h in hooks: h.remove()
    pi = _to_per_image(records, baselines, ints)
    summaries["soft_alpha"] = _summarize(pi, baselines, f"soft_alpha={args.alpha}")
    (out_dir / "conds" / "soft_alpha.json").write_text(json.dumps({"summary": summaries["soft_alpha"], "per_image": pi}, indent=2))

    # ----- hard mask -----
    print(f"\n[unified] === hard −∞ mask ===")
    m = ExpertMasker(targets, n_experts=n_experts)
    hooks = m.register_on_model(model.model)
    try:
        ints = _generate_set(model, records, labeler, "hard_mask")
    finally:
        for h in hooks: h.remove()
    pi = _to_per_image(records, baselines, ints)
    summaries["hard_mask"] = _summarize(pi, baselines, "hard_mask")
    (out_dir / "conds" / "hard_mask.json").write_text(json.dumps({"summary": summaries["hard_mask"], "per_image": pi}, indent=2))

    # ----- logit shift δ = −ln α -----
    print(f"\n[unified] === logit-shift δ={delta:.3f} ===")
    sh = ExpertLogitShifter(targets, delta=delta, n_experts=n_experts)
    sh.register_on_model(model.model)
    try:
        ints = _generate_set(model, records, labeler, f"logit_shift_d{delta:.2f}")
    finally:
        sh.remove()
    pi = _to_per_image(records, baselines, ints)
    summaries["logit_shift"] = _summarize(pi, baselines, f"logit_shift_delta={delta:.3f}")
    (out_dir / "conds" / "logit_shift.json").write_text(json.dumps({"summary": summaries["logit_shift"], "per_image": pi}, indent=2))

    # ----- probe-conditional α -----
    print(f"\n[unified] === probe-conditional α={args.alpha} thr={args.threshold} ===")
    pc = ProbeConditionalScaler(
        target_expert_flat_indices=targets,
        scale_factor=args.alpha,
        probe_inference_npz=args.probe_inference_npz,
        threshold=args.threshold,
        n_experts=n_experts,
    )
    pc.register_on_model(model.model)
    try:
        ints = _generate_set(model, records, labeler, f"probe_cond_a{args.alpha}_t{args.threshold}")
    finally:
        pc.remove()
    pi = _to_per_image(records, baselines, ints)
    summaries["probe_conditional"] = _summarize(pi, baselines, f"probe_conditional_alpha={args.alpha}_thr={args.threshold}")
    (out_dir / "conds" / "probe_conditional.json").write_text(json.dumps({"summary": summaries["probe_conditional"], "per_image": pi}, indent=2))

    # ----- save unified summary -----
    out = {
        "n_images": len(records),
        "alpha": args.alpha,
        "threshold": args.threshold,
        "delta": delta,
        "targets": targets,
        "target_source": src,
        "model_path": args.model_path,
        "summaries": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== UNIFIED SUMMARY ===")
    print(f"{'condition':<35}{'baseline':>10}{'interv.':>10}{'Δ rel %':>10}{'fluency':>10}{'fix':>5}{'brk':>5}")
    for cond, s in summaries.items():
        print(f"{s['condition']:<35}{s['baseline_chair_i']:>10.4f}{s['intervention_chair_i']:>10.4f}"
              f"{s['delta_chair_i_rel_pct']:>+10.2f}{s['fluency_f1_grounded']:>10.4f}"
              f"{s['n_fixed']:>5}{s['n_broken']:>5}")
    print(f"\n[unified] saved -> {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
