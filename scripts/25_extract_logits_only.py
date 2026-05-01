#!/usr/bin/env python
# scripts/25_extract_logits_only.py
"""
Re-run the model on the existing 500 captions and save per-token RAW PRE-SOFTMAX
ROUTER LOGITS to a parallel cache directory. The wrapper now captures both
combine_weights and logits in the same hook (see _register_gate_hooks); this
script just dumps the logits side.

Why a separate cache: combine_weights are post-softmax + top-k masked, so half
the entries are 0 by construction. Raw logits expose un-selected expert
magnitudes and routing uncertainty that the softmax+top-k composition destroys.

We use the SAME tokenization / SAME image order as the original gate cache, so
the resulting logit tensors slot directly into GateDatasetBuilder by pointing
its --gate_cache_dir at the new directory.

Usage:
  python scripts/25_extract_logits_only.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --logits_cache_dir results/gates_logits
"""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--logits_cache_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.logits_cache_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        data = json.load(f)
    print(f"[logit-extract] {len(data['results'])} captions to process")

    model = MoELLaVAWrapper()
    model.load(args.model_path)

    written = 0
    for record in tqdm(data["results"], desc="Extracting router logits"):
        out_path = out / f"{record['image_id']}.pt"
        if out_path.exists():
            continue
        _ = model.generate(record["image_path"], PROMPT)
        logits = model.get_gate_logits()
        if not logits:
            print(f"[logit-extract] WARNING: no logits captured for {record['image_id']}")
            continue
        torch.save(logits, out_path)
        written += 1

    print(f"[logit-extract] wrote {written} logit tensors to {out}")


if __name__ == "__main__":
    main()
