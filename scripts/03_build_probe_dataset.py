#!/usr/bin/env python
# scripts/03_build_probe_dataset.py
"""
Merge caption labels + gate tensors into a single probe dataset .pt file.

Now requires --model_path so we can instantiate the model's tokenizer (subword
alignment). Tokenization is CPU-only and fast.
"""
import argparse
import json
from pathlib import Path

import torch

from src.data.dataset_builder import GateDatasetBuilder
from src.models.tokenizer_loader import load_moe_llava_tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--captions_json", required=True)
    p.add_argument("--gate_cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True,
                   help="HF id or local path of the VLM whose tokenizer produced the gates")
    p.add_argument("--n_experts", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=12)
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

    print(f"Dataset shape: X={tuple(X.shape)}, y={tuple(y.shape)}")
    print(f"  Hallucinated: {int(y.sum())}, Grounded: {int((y == 0).sum())}")

    out_path = Path(args.output_dir) / "probe_dataset.pt"
    torch.save({"X": X, "y": y}, out_path)
    print(f"Saved probe dataset to {out_path}")


if __name__ == "__main__":
    main()
