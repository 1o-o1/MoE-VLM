#!/usr/bin/env python
# scripts/11_mask_sweep.py
"""
Mask-based expert-suppression sweep (SAFEx-style: logit = -inf + renorm + top-k
on reduced candidate set). Complements scripts/08_alpha_sweep.py which uses the
softer multiplicative scaling primitive.

Runs baseline + one entry per target-subset. For MoE-LLaVA-StableLM-1.6B-4e
with SES targets [4, 47, 17]:

    mask=[]             -> baseline (same pool as alpha-sweep)
    mask=[4]            -> ablate L1*E0 alone
    mask=[47]           -> ablate L11*E3 alone
    mask=[17]           -> ablate L4*E1 alone
    mask=[4, 47, 17]    -> full mask

For each run we write:
    results/mask_sweep/mask_{tag}.json    -- per-image records
    results/mask_sweep/summary.json       -- aggregate rollup (one row per mask set)

Metrics mirror scripts/08_alpha_sweep.py exactly so the tables are directly
comparable.
"""
import argparse
import json
from pathlib import Path
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.data.chair_labeler import CHAIRLabeler
from src.intervention.expert_masker import ExpertMasker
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


def _tag(mask_set: list[int]) -> str:
    if not mask_set:
        return "baseline"
    return "_".join(str(m) for m in mask_set)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--stability_json", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--mask_sets",
        nargs="*",
        default=None,
        help="Space-separated list of comma-joined flat_idx sets, e.g. "
             "'4 47 17 4,47,17 ,'. Use a bare comma ',' for the empty set (baseline).",
    )
    return p.parse_args()


def _resolve_targets(stability: dict) -> list[int]:
    ses = stability.get("ses_significant") or []
    if ses:
        return [int(e["flat_idx"]) for e in ses]
    top = stability.get("top_hallucination_experts") or []
    if not top:
        raise RuntimeError("stability.json has no SES or HAS targets")
    return [int(e["flat_idx"]) for e in top[:3]]


def _parse_mask_sets(raw: list[str] | None, targets: list[int]) -> list[list[int]]:
    """Returns list-of-lists. The CLI encodes each mask set as comma-joined
    flat_idxs, and ',' (bare comma) denotes the empty set / baseline."""
    if raw is None:
        # Default: baseline + each target alone + all targets together.
        return [[]] + [[t] for t in targets] + [sorted(targets)]
    out: list[list[int]] = []
    for s in raw:
        if s == "," or s == "":
            out.append([])
        else:
            out.append(sorted(int(x) for x in s.split(",") if x.strip()))
    return out


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        records = json.load(f)["results"][:args.n_images]

    with open(args.stability_json) as f:
        stability = json.load(f)
    targets = _resolve_targets(stability)
    n_experts = int(stability.get("n_experts", 4))
    mask_sets = _parse_mask_sets(args.mask_sets, targets)
    print(f"Targets (SES): {targets}  n_experts={n_experts}")
    print(f"Mask sets to run: {mask_sets}")

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    labeler = CHAIRLabeler()

    # Shared baseline (mask_set == []). Compute once, reuse for deltas.
    baselines = {}
    for rec in tqdm(records, desc="Baseline"):
        cap = model.generate(rec["image_path"], PROMPT)
        ci, cs, labels, hal = _label(cap, rec["gt_objects"], labeler)
        baselines[rec["image_id"]] = {
            "caption": cap, "chair_i": ci, "chair_s": cs,
            "token_labels": labels, "hallucinated_tokens": hal,
        }

    summary_rows = []
    for mask_set in mask_sets:
        tag = _tag(mask_set)
        print(f"\n=== mask={mask_set} (tag={tag}) ===")
        if not mask_set:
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
            masker = ExpertMasker(mask_set, n_experts=n_experts)
            handles = masker.register_on_model(model.model)
            per_image = []
            try:
                for rec in tqdm(records, desc=f"mask={tag}"):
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
                for h in handles:
                    h.remove()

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
            "mask": mask_set,
            "mask_tag": tag,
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
            "targets_available": targets,
        }
        summary_rows.append(row)
        with open(Path(args.output_dir) / f"mask_{tag}.json", "w") as f:
            json.dump({"summary": row, "per_image": per_image}, f, indent=2)
        print(json.dumps(row, indent=2))

    with open(Path(args.output_dir) / "summary.json", "w") as f:
        json.dump({"rows": summary_rows, "targets": targets,
                   "target_source": stability.get("target_source", "ses_significant")}, f, indent=2)
    print("Saved mask_sweep summary.json")


if __name__ == "__main__":
    main()
