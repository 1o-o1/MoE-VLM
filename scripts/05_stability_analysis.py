#!/usr/bin/env python
# scripts/05_stability_analysis.py
"""
Compute SAFEx-style expert hallucination affinity + SES bootstrap stability.

SES: per-expert pi = fraction of bootstraps in which the expert ranks in the
top-k by HAS. Experts with pi >= --ses_threshold are "SES-significant" and
get used as intervention targets downstream.

Usage:
  python scripts/05_stability_analysis.py \
    --gate_cache_dir results/gates \
    --captions_json results/captions/captions.json \
    --output_dir results/probe \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --n_experts 4 --n_layers 12 \
    --ses_n_boot 1000 --ses_threshold 0.95 --ses_top_k 10 --ses_seed 0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.data.dataset_builder import GateDatasetBuilder
from src.models.tokenizer_loader import load_moe_llava_tokenizer
from src.probing.safex_stability import ExpertStabilityAnalyzer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gate_cache_dir", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--n_experts", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--top_k", type=int, default=10)
    # SES bootstrap
    p.add_argument("--ses_n_boot", type=int, default=1000)
    p.add_argument("--ses_threshold", type=float, default=0.95)
    p.add_argument("--ses_top_k", type=int, default=10)
    p.add_argument("--ses_seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        data = json.load(f)

    tokenizer = load_moe_llava_tokenizer(args.model_path)
    builder = GateDatasetBuilder(
        n_experts=args.n_experts, n_layers=args.n_layers, tokenizer=tokenizer
    )
    X, y = builder.build(data["results"], args.gate_cache_dir)
    print(f"Dataset: {tuple(X.shape)}, hallucinated={int(y.sum())}, grounded={int((y == 0).sum())}")

    analyzer = ExpertStabilityAnalyzer(n_experts=args.n_experts, n_layers=args.n_layers)
    has_scores = analyzer.compute_hallucination_affinity(X.numpy(), y.numpy())
    top_experts = analyzer.top_k_hallucination_experts(has_scores, k=args.top_k)

    print(f"\nTop-{args.top_k} hallucination-prone experts (raw HAS):")
    for e in top_experts:
        print(f"  Layer {e.layer_idx}, Expert {e.expert_idx}: HAS={e.has_score:.4f}")

    stability = analyzer.compute_stability(X.numpy(), y.numpy())

    # --- SES bootstrap ---
    ses_pi = analyzer.compute_ses_bootstrap(
        X.numpy(), y.numpy(),
        n_boot=args.ses_n_boot, top_k=args.ses_top_k, seed=args.ses_seed,
    )
    # Strict SES: cells passing the bootstrap threshold (no fallback).
    strict_significant = sorted(
        [fi for fi, pi in ses_pi.items() if pi >= args.ses_threshold],
        key=lambda fi: -ses_pi[fi],
    )

    # Target set used downstream: strict if available, else top-3 by pi
    # (fallback so the intervention has cardinality parity across models).
    fallback_used = False
    if len(strict_significant) >= 3:
        target_flat_ids = strict_significant
        target_set_source = "strict_ses"
    else:
        fallback_used = True
        target_flat_ids = sorted(ses_pi.keys(), key=lambda fi: -ses_pi[fi])[:3]
        target_set_source = "top3_fallback"

    def _meta(flat_ids):
        return [
            {
                "flat_idx": int(fi),
                "layer_idx": int(fi) // args.n_experts,
                "expert_idx": int(fi) % args.n_experts,
                "pi": float(ses_pi[fi]),
                "has_score": float(has_scores[fi]),
            }
            for fi in flat_ids
        ]

    strict_meta = _meta(strict_significant)
    target_meta = _meta(target_flat_ids)

    print(f"\nStrict SES (pi >= {args.ses_threshold}): "
          f"{len(strict_meta)} cells")
    for e in strict_meta:
        print(f"  flat_idx={e['flat_idx']} layer={e['layer_idx']} expert={e['expert_idx']} "
              f"pi={e['pi']:.3f} HAS={e['has_score']:.4f}")
    if fallback_used:
        print(f"\nTarget set source: top3_fallback "
              f"(strict cardinality {len(strict_meta)} < 3)")
        for e in target_meta:
            tag = "  [strict]" if e["flat_idx"] in strict_significant else "  [fallback]"
            print(f"  flat_idx={e['flat_idx']} pi={e['pi']:.3f} HAS={e['has_score']:.4f}{tag}")

    results = {
        "top_hallucination_experts": [
            {
                "flat_idx": int(e.layer_idx * args.n_experts + e.expert_idx),
                "layer_idx": e.layer_idx,
                "expert_idx": e.expert_idx,
                "has_score": e.has_score,
            } for e in top_experts
        ],
        "ses_pi_per_expert": {int(k): float(v) for k, v in ses_pi.items()},
        # New explicit fields per docs/feedback.md P0 #1 + plan Phase 1:
        "strict_ses": strict_meta,
        "target_set": target_meta,
        "target_set_source": target_set_source,
        # Legacy fields kept for backward-compat with already-cached results
        # and downstream scripts that read `ses_significant`:
        "ses_significant": target_meta,
        "ses_fallback": fallback_used,
        "bootstrap_config": {
            "n_boot": args.ses_n_boot, "threshold": args.ses_threshold,
            "top_k": args.ses_top_k, "seed": args.ses_seed,
        },
        "n_experts": args.n_experts, "n_layers": args.n_layers,
    }

    out_path = Path(args.output_dir) / "stability.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    np.save(Path(args.output_dir) / "has_scores.npy", has_scores)
    np.save(Path(args.output_dir) / "stability_scores.npy", stability)
    print(f"\nSaved stability results to {args.output_dir}")


if __name__ == "__main__":
    main()
