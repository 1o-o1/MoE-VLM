#!/usr/bin/env python
# scripts/07_pope_eval.py
"""
POPE evaluation on MoE-LLaVA, baseline and (optionally) intervened.

Expected DGX layout:
  /home/researcher/POPE/coco/coco_pope_{random,popular,adversarial}.json
  /home/researcher/coco/val2014/   <- image_root (POPE images)

Usage:
  # Baseline
  python scripts/07_pope_eval.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --pope_dir /home/researcher/POPE/coco \
    --image_root /home/researcher/coco/val2014 \
    --output_dir results/pope \
    --condition baseline

  # Intervened (SES-targeted, alpha 0.2)
  python scripts/07_pope_eval.py ... --condition intervened \
    --stability_json results/probe/stability.json --alpha 0.2
"""
import argparse
import json
from pathlib import Path
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.intervention.logit_scaler import ExpertLogitScaler
from src.eval.pope import (
    load_pope_split,
    parse_yes_no,
    resolve_image_path,
    score_predictions,
)


SPLITS = ["random", "popular", "adversarial"]
PROMPT_TMPL = "{question} Please answer yes or no."


def _run_split(model, entries, image_root):
    preds = []
    replies = []
    for e in tqdm(entries, desc="POPE"):
        img = resolve_image_path(e, image_root)
        reply = model.generate(
            img, PROMPT_TMPL.format(question=e["text"]), max_new_tokens=5
        )
        replies.append(reply)
        preds.append(parse_yes_no(reply))
    return preds, replies


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--pope_dir", required=True)
    p.add_argument("--image_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--condition", choices=["baseline", "intervened"], default="baseline")
    p.add_argument("--stability_json", default=None)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--n_limit", type=int, default=0, help="0 = all")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = MoELLaVAWrapper()
    model.load(args.model_path)

    hooks = []
    if args.condition == "intervened":
        assert args.stability_json, "--stability_json required for intervened run"
        with open(args.stability_json) as f:
            st = json.load(f)
        if st.get("ses_significant"):
            targets = [int(e["flat_idx"]) for e in st["ses_significant"]]
            src = "ses_significant" + (" (fallback)" if st.get("ses_fallback") else "")
        else:
            targets = [int(e["flat_idx"]) for e in st["top_hallucination_experts"][:3]]
            src = "top_hallucination_experts[:3]"
        n_experts = int(st.get("n_experts", 4))
        scaler = ExpertLogitScaler(targets, scale_factor=args.alpha, n_experts=n_experts)
        hooks = scaler.register_on_model(model.model)
        print(f"[pope] intervention targets={targets} ({src}) alpha={args.alpha}")

    try:
        summary = {}
        for split in SPLITS:
            candidates = [
                Path(args.pope_dir) / f"coco_pope_{split}.jsonl",
                Path(args.pope_dir) / f"coco_pope_{split}.json",
            ]
            jsonl = next((c for c in candidates if c.exists()), None)
            if jsonl is None:
                print(f"[pope] missing {split}, skipping")
                continue
            entries = load_pope_split(str(jsonl))
            if args.n_limit and args.n_limit < len(entries):
                entries = entries[: args.n_limit]
            preds, replies = _run_split(model, entries, args.image_root)
            metrics = score_predictions(entries, preds)
            summary[split] = metrics
            tag = args.condition if args.condition == "baseline" else f"intervened_a{args.alpha}"
            with open(out / f"pope_{split}_{tag}.json", "w") as f:
                json.dump({
                    "metrics": metrics,
                    "predictions": preds,
                    "raw_replies": replies,
                    "labels": [e["label"] for e in entries],
                    "condition": args.condition,
                    "alpha": args.alpha if args.condition == "intervened" else None,
                }, f, indent=2)
            print(f"{split}: {metrics}")
    finally:
        for h in hooks:
            h.remove()

    agg_name = (
        f"summary_{args.condition}.json" if args.condition == "baseline"
        else f"summary_intervened_a{args.alpha}.json"
    )
    with open(out / agg_name, "w") as f:
        json.dump({"condition": args.condition, "alpha": args.alpha, "splits": summary}, f, indent=2)
    print(f"Saved {out / agg_name}")


if __name__ == "__main__":
    main()
