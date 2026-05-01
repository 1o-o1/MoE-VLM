#!/usr/bin/env python
# scripts/18_mme_hallucination_eval.py
"""
MME-Hallucination evaluation, matched to VCD's Table 2 protocol.

Loads MME from HuggingFace `lmms-lab/MME` (parquet shards, single dataset call,
no manual download). Each row = (question_id, image=PIL.Image, question,
answer, category). The hallucination subset = {existence, count, position,
color}, 60 question-pairs per subtask (30 images × 2 yes/no questions).

Official scoring (Fu et al., MME):
  accuracy   = correct / N
  accuracy+  = fraction of images where BOTH paired questions are correct
  subscore   = (accuracy + accuracy+) * 100   ∈ [0, 200]
  total      = sum of subscores over the 4 hallucination subtasks ∈ [0, 800]

Usage:
  python scripts/18_mme_hallucination_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --output results/mme/baseline.json --condition baseline

  python scripts/18_mme_hallucination_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --stability_json results/probe/stability.json --alpha 0.3 \
    --output results/mme/alpha_0.3.json --condition intervened
"""
import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.intervention.logit_scaler import ExpertLogitScaler
from src.eval.pope import parse_yes_no


HALLUCINATION_SUBTASKS = {"existence", "count", "position", "color"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--mme_repo", default="lmms-lab/MME",
                   help="HuggingFace dataset id")
    p.add_argument("--output", required=True)
    p.add_argument("--condition", choices=["baseline", "intervened"], required=True)
    p.add_argument("--stability_json", default=None)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--targets_override", nargs="*", type=int, default=None)
    p.add_argument("--cache_dir", default="results/mme/_image_cache",
                   help="Where to dump decoded PIL images for the wrapper")
    return p.parse_args()


def _stage_image(row, cache_dir: Path) -> str:
    """Save the row's PIL image to disk if not already there; return its path."""
    qid = str(row["question_id"]).replace("/", "_")
    out = cache_dir / f"{qid}.jpg"
    if not out.exists():
        img = row["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(out, format="JPEG", quality=92)
    return str(out)


def _score_subtask(records):
    n = len(records)
    correct = sum(1 for r in records if r["pred"] == r["gt"])
    accuracy = correct / n if n else 0.0
    by_image = defaultdict(list)
    for r in records:
        by_image[r["image_id"]].append(r["pred"] == r["gt"])
    plus_correct = sum(1 for v in by_image.values() if len(v) >= 2 and all(v))
    accuracy_plus = plus_correct / len(by_image) if by_image else 0.0
    return {
        "n_pairs": n,
        "n_images": len(by_image),
        "accuracy": accuracy,
        "accuracy_plus": accuracy_plus,
        "subscore_out_of_200": (accuracy + accuracy_plus) * 100.0,
    }


def main():
    args = parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[mme] loading dataset {args.mme_repo}")
    ds = load_dataset(args.mme_repo, split="test")
    ds = ds.filter(lambda r: r["category"] in HALLUCINATION_SUBTASKS)
    print(f"[mme] hallucination subset rows: {len(ds)}")

    print(f"[mme] loading model {args.model_path}")
    model = MoELLaVAWrapper()
    model.load(args.model_path)

    targets = None
    hooks = []
    if args.condition == "intervened":
        with open(args.stability_json) as f:
            stab = json.load(f)
        if args.targets_override:
            targets = sorted(int(t) for t in args.targets_override)
        else:
            ses = stab.get("ses_significant") or stab.get("top_hallucination_experts", [])[:3]
            targets = sorted(int(e["flat_idx"]) for e in ses)
        n_experts = int(stab.get("n_experts", 4))
        scaler = ExpertLogitScaler(targets, scale_factor=args.alpha,
                                   n_experts=n_experts)
        hooks = scaler.register_on_model(model.model)
        print(f"[mme] intervened: targets={targets} alpha={args.alpha}")

    by_subtask = defaultdict(list)
    try:
        for row in tqdm(ds, desc="MME"):
            sub = row["category"]
            img_path = _stage_image(row, cache_dir)
            # MME questions already include "Please answer yes or no." but
            # double-up trivially in case a release dropped it.
            q = row["question"]
            if "yes or no" not in q.lower():
                q = q + " Please answer yes or no."
            reply = model.generate(img_path, q, max_new_tokens=5)
            pred = parse_yes_no(reply)
            gt = row["answer"].strip().lower()
            by_subtask[sub].append({
                "question_id": row["question_id"],
                "image_id": Path(img_path).stem.split("_q")[0]
                            if "_q" in Path(img_path).stem else Path(img_path).stem,
                "category": sub,
                "question": row["question"],
                "reply": reply,
                "pred": pred,
                "gt": gt,
            })
    finally:
        for h in hooks:
            h.remove()

    # Use original dataset's image identity for accuracy+ pairing: rows that
    # share a question_id prefix belong to the same image (MME convention).
    # The HF parquet uses unique question_ids per question; we group by image
    # by hashing the image bytes — but a simpler robust fallback is to group
    # within a subtask such that the 60 questions split into 30 image-pairs
    # in dataset order (MME's release order is yes-question then no-question
    # per image). We rely on that ordering below.
    summary_subtasks = {}
    for sub, recs in by_subtask.items():
        # pair each adjacent (yes-q, no-q) tuple as one image
        for i in range(0, len(recs), 2):
            recs[i]["image_id"] = f"{sub}_img_{i//2:03d}"
            if i + 1 < len(recs):
                recs[i + 1]["image_id"] = f"{sub}_img_{i//2:03d}"
        summary_subtasks[sub] = _score_subtask(recs)

    summary = {
        "condition": args.condition,
        "alpha": args.alpha if args.condition == "intervened" else None,
        "targets": targets,
        "subtasks": summary_subtasks,
        "total_out_of_800": sum(s["subscore_out_of_200"] for s in summary_subtasks.values()),
        "model_path": args.model_path,
    }
    full = {"summary": summary, "rows": dict(by_subtask)}
    with open(args.output, "w") as f:
        json.dump(full, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[mme] saved -> {args.output}")


if __name__ == "__main__":
    main()
