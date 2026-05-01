#!/usr/bin/env python
# scripts/12_expert_profiles.py
"""
Characterize each expert by the tokens it routes most strongly to
(Expert-Strikes-Back style, adapted for VLM caption generation).

Reads the existing gate cache in `results/gates/{image_id}.pt` so it needs
NO GPU — we piggyback on whatever was captured during the original
caption-generation run in scripts/01+02.

For every one of the 48 experts (12 MoE layers x 4 experts):
  - For each cached image: load {layer_name: Tensor[n_generated, n_experts]}.
  - Re-tokenize the caption with byte-level offsets to recover the word
    parenting each subword row.
  - For each (expert, word) pair, track the single highest-gate-weight
    observation across the whole corpus.

Output: results/analysis/expert_profiles.json with one record per expert:
    {"flat_idx", "moe_layer_rank", "expert_idx",
     "n_samples", "mean_weight",
     "top_tokens": [{"token", "weight", "image_id", "sample_context"}, ...]}
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from src.data.dataset_builder import _word_spans
from src.models.tokenizer_loader import load_moe_llava_tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True,
                   help="HF id or snapshot dir (only the tokenizer is loaded).")
    p.add_argument("--captions_json", required=True)
    p.add_argument("--gate_cache_dir", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--top_k_tokens", type=int, default=50)
    return p.parse_args()


def _word_for_offset(sw_start: int, sw_end: int,
                     words: list[tuple[int, int, str]]) -> str | None:
    if sw_end <= sw_start:
        return None
    mid = (sw_start + sw_end) // 2
    for ws, we, w in words:
        if ws <= mid < we:
            return w
    for ws, we, w in words:
        if sw_start < we and sw_end > ws:
            return w
    return None


def _ctx_snippet(words: list[tuple[int, int, str]], word: str, k: int = 2) -> str:
    ws_list = [w for _, _, w in words]
    for i, w in enumerate(ws_list):
        if w == word:
            lo = max(0, i - k)
            hi = min(len(ws_list), i + k + 1)
            before = " ".join(ws_list[lo:i])
            after = " ".join(ws_list[i + 1:hi])
            return f"{before} **{word}** {after}".strip()
    return word


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_moe_llava_tokenizer(args.model_path)

    with open(args.captions_json) as f:
        records = json.load(f)["results"][:args.n_images]
    gate_dir = Path(args.gate_cache_dir)

    # best_per_expert[flat_idx][word] = (weight, image_id, snippet)
    best_per_expert: dict[int, dict[str, tuple[float, str, str]]] = defaultdict(dict)
    n_samples_per_expert: dict[int, int] = defaultdict(int)
    sum_weight_per_expert: dict[int, float] = defaultdict(float)

    layer_keys_ordered: list[str] = []
    n_experts: int | None = None
    n_misaligned = 0
    n_missing_cache = 0

    for rec in tqdm(records, desc="Scanning gate cache"):
        image_id = rec["image_id"]
        gate_path = gate_dir / f"{image_id}.pt"
        if not gate_path.exists():
            n_missing_cache += 1
            continue
        cap = rec.get("caption", "")
        if not cap:
            continue
        gates = torch.load(gate_path, map_location="cpu", weights_only=False)
        if not layer_keys_ordered:
            layer_keys_ordered = sorted(gates.keys())
        if n_experts is None:
            n_experts = int(gates[layer_keys_ordered[0]].shape[-1])

        enc = tokenizer(cap, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc["offset_mapping"]
        if not offsets:
            continue

        # All layers should have identical row counts; take the first for alignment.
        first_rows = gates[layer_keys_ordered[0]].shape[0]
        # Arcade100k occasionally splits an implicit leading space into an extra
        # token that the decoder emitted without a gate row (special-token path).
        # Align by truncating to the shorter of the two sequences.
        n_align = min(first_rows, len(offsets))
        if n_align != len(offsets) or n_align != first_rows:
            n_misaligned += 1

        words = _word_spans(cap)

        for moe_rank, key in enumerate(layer_keys_ordered):
            rows = gates[key][:n_align]    # [n_align, E]
            for ti in range(n_align):
                sw_s, sw_e = offsets[ti]
                w = _word_for_offset(sw_s, sw_e, words)
                if w is None:
                    continue
                if not any(c.isalpha() for c in w):
                    continue
                w_key = w.strip(".,!?;:\"'()[]{}").lower()
                if not w_key:
                    continue
                row = rows[ti]
                for ei in range(row.shape[0]):
                    flat = moe_rank * n_experts + ei
                    wt = float(row[ei].item())
                    n_samples_per_expert[flat] += 1
                    sum_weight_per_expert[flat] += wt
                    prev = best_per_expert[flat].get(w_key)
                    if prev is None or wt > prev[0]:
                        snippet = _ctx_snippet(words, w, k=2)
                        best_per_expert[flat][w_key] = (wt, str(image_id), snippet)

    # Rank per expert.
    profiles = []
    for flat in sorted(best_per_expert.keys()):
        word_best = best_per_expert[flat]
        top = sorted(word_best.items(), key=lambda kv: -kv[1][0])[:args.top_k_tokens]
        top_tokens = [
            {"token": w, "weight": wt, "image_id": img, "sample_context": snip}
            for w, (wt, img, snip) in top
        ]
        moe_rank = flat // n_experts
        expert_idx = flat % n_experts
        mean_wt = sum_weight_per_expert[flat] / max(1, n_samples_per_expert[flat])
        profiles.append({
            "flat_idx": flat,
            "moe_layer_rank": moe_rank,
            "expert_idx": expert_idx,
            "n_samples": n_samples_per_expert[flat],
            "mean_weight": mean_wt,
            "top_tokens": top_tokens,
        })

    out = {
        "n_images_scanned": len(records) - n_missing_cache,
        "n_images_missing_cache": n_missing_cache,
        "n_misaligned": n_misaligned,
        "n_experts": n_experts,
        "n_moe_layers": len(layer_keys_ordered),
        "layer_keys": layer_keys_ordered,
        "profiles": profiles,
    }
    (out_dir / "expert_profiles.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {len(profiles)} expert profiles to {out_dir / 'expert_profiles.json'}")
    print(f"misaligned records: {n_misaligned}, missing cache: {n_missing_cache}")


if __name__ == "__main__":
    main()
