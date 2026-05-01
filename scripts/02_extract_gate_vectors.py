#!/usr/bin/env python
# scripts/02_extract_gate_vectors.py
"""
Re-runs MoE-LLaVA on previously generated captions and saves gate tensors.
Usage: python scripts/02_extract_gate_vectors.py \
    --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
    --captions_json results/captions/captions.json \
    --gate_cache_dir results/gates
"""
import argparse
import json
import torch
from pathlib import Path
from tqdm import tqdm

from src.models.moe_llava_wrapper import MoELLaVAWrapper

PROMPT = "Please describe this image in one sentence, naming the objects you see."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True)
    p.add_argument("--gate_cache_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    Path(args.gate_cache_dir).mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        data = json.load(f)

    model = MoELLaVAWrapper()
    model.load(args.model_path)

    for record in tqdm(data["results"], desc="Extracting gate vectors"):
        out_path = Path(args.gate_cache_dir) / f"{record['image_id']}.pt"
        if out_path.exists():
            continue
        _ = model.generate(record["image_path"], PROMPT)
        gates = model.get_gate_weights()
        torch.save(gates, out_path)

    print(f"Saved gate tensors to {args.gate_cache_dir}")


if __name__ == "__main__":
    main()
