#!/usr/bin/env python
# scripts/04_train_probe.py
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset_builder import GateDatasetBuilder
from src.models.tokenizer_loader import load_moe_llava_tokenizer
from src.probing.linear_probe import HallucinationProbe


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--captions_json", required=True)
    p.add_argument("--gate_cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True)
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
    print(f"Dataset: {tuple(X.shape)}, hallucinated={int(y.sum())}, grounded={int((y == 0).sum())}")

    probe = HallucinationProbe()
    metrics = probe.fit(X.numpy(), y.numpy())
    print(f"AUROC={metrics['auroc']:.4f}  F1={metrics['f1']:.4f}  Acc={metrics['accuracy']:.4f}")

    out = Path(args.output_dir)
    torch.save({"X": X, "y": y}, out / "probe_dataset.pt")
    np.save(out / "probe_weights.npy", probe.get_hallucination_expert_weights())
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
