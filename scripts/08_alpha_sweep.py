#!/usr/bin/env python
# scripts/08_alpha_sweep.py
"""
Sweep intervention alpha over {0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0}.

Targets: SES-significant experts from results/probe/stability.json (falls
back to top_hallucination_experts if SES is unavailable).

For each alpha we record:
  - baseline/intervention CHAIRi (instance level)
  - baseline/intervention CHAIRs (sentence level: 1 if any hallucinated token
    in the caption else 0)
  - fluency F1 (intervention caption vs baseline caption) on baseline-GROUNDED
    images, so fluency captures "does the edit preserve good captions".

Writes:
  results/alpha_sweep/alpha_{alpha}.json   -- per-image records
  results/alpha_sweep/summary.json         -- aggregate rollup (one row per alpha)
"""
import argparse
import json
from pathlib import Path
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.logit_scaler import ExpertLogitScaler
from src.eval.bertscore_proxy import fluency_f1


ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
PROMPT = "Please describe this image in one sentence, naming the objects you see."


def _label(caption, gt_objects, labeler):
    """Return per-image labels using the positional CHAIR labeler.

    chair_i / chair_s are computed from the positional list so duplicate
    object mentions are counted as separate instances (paper-grade CHAIR-i).
    The dict-shaped `labels` and the `hal` list are still returned for
    HTML / token_labels JSON compatibility downstream — those callers look
    up by token string and do not care about duplicates.
    """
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
    p.add_argument("--alphas", nargs="*", type=float, default=ALPHAS)
    p.add_argument(
        "--targets_override",
        nargs="*",
        type=int,
        default=None,
        help="Override target flat_idx set (e.g. '17' for single L4*E1). "
             "When unset, falls back to SES-significant from stability.json.",
    )
    return p.parse_args()


def _resolve_targets(stability: dict) -> tuple[list[int], str]:
    ses = stability.get("ses_significant") or []
    if ses:
        return [int(e["flat_idx"]) for e in ses], "ses_significant" + (
            " (fallback top-3)" if stability.get("ses_fallback") else ""
        )
    top = stability.get("top_hallucination_experts") or []
    if not top:
        raise RuntimeError("stability.json has no SES or HAS targets")
    return [int(e["flat_idx"]) for e in top[:3]], "top_hallucination_experts[:3]"


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        all_records = json.load(f)["results"]
    records = all_records[:args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    if args.targets_override:
        targets = sorted(int(t) for t in args.targets_override)
        src = f"targets_override={targets}"
    else:
        targets, src = _resolve_targets(stability)
    n_experts = int(stability.get("n_experts", 4))
    print(f"Targets ({src}): {targets}  n_experts={n_experts}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    # Baseline captions (no intervention) — run once, reused across alphas.
    baselines = {}
    for rec in tqdm(records, desc="Baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        baselines[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }

    summary_rows = []
    for alpha in args.alphas:
        print(f"\n=== alpha={alpha} ===")
        if alpha == 1.0:
            # alpha=1.0 is a no-op; reuse baseline to save compute.
            per_image = [
                {
                    "image_id": rec["image_id"],
                    "image_path": rec["image_path"],
                    "gt_objects": rec["gt_objects"],
                    "baseline": baselines[rec["image_id"]],
                    "intervention": dict(baselines[rec["image_id"]]),
                    "delta_chair_i": 0.0,
                }
                for rec in records
            ]
        else:
            scaler = ExpertLogitScaler(targets, scale_factor=alpha, n_experts=n_experts)
            hooks = scaler.register_on_model(model.model)
            per_image = []
            try:
                for rec in tqdm(records, desc=f"alpha={alpha}"):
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

        # Fluency on baseline-grounded images (no hallucination in baseline caption)
        grounded = [p for p in per_image
                    if p["baseline"]["chair_i"] == 0 and p["baseline"]["chair_s"] == 0]
        if grounded:
            f1s = fluency_f1(
                [p["intervention"]["caption"] for p in grounded],
                [p["baseline"]["caption"] for p in grounded],
            )
            fluency_mean = sum(f1s) / len(f1s)
        else:
            f1s, fluency_mean = [], 0.0

        ci_b = [p["baseline"]["chair_i"] for p in per_image]
        ci_i = [p["intervention"]["chair_i"] for p in per_image]
        cs_b = [p["baseline"]["chair_s"] for p in per_image]
        cs_i = [p["intervention"]["chair_s"] for p in per_image]

        row = {
            "alpha": alpha,
            "n_images": len(per_image),
            "baseline_chair_i": sum(ci_b) / len(ci_b),
            "intervention_chair_i": sum(ci_i) / len(ci_i),
            "baseline_chair_s": sum(cs_b) / len(cs_b),
            "intervention_chair_s": sum(cs_i) / len(cs_i),
            "fluency_f1_grounded": fluency_mean,
            "n_grounded_for_fluency": len(grounded),
            "n_fixed": sum(1 for p in per_image
                           if p["baseline"]["chair_i"] > 0 and p["intervention"]["chair_i"] == 0),
            "n_broken": sum(1 for p in per_image
                            if p["baseline"]["chair_i"] == 0 and p["intervention"]["chair_i"] > 0),
            "targets": targets,
        }
        summary_rows.append(row)
        with open(Path(args.output_dir) / f"alpha_{alpha}.json", "w") as f:
            json.dump({"summary": row, "per_image": per_image}, f, indent=2)
        print(json.dumps(row, indent=2))

    with open(Path(args.output_dir) / "summary.json", "w") as f:
        json.dump({"rows": summary_rows, "targets": targets, "target_source": src}, f, indent=2)
    print("Saved alpha_sweep summary.json")


if __name__ == "__main__":
    main()
