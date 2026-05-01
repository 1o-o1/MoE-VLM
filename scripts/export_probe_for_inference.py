#!/usr/bin/env python
# scripts/export_probe_for_inference.py
"""
Export the LogReg + StandardScaler probe pipeline to a single .npz so it can
be loaded inside an inference hook without sklearn at runtime.

Saves: scaler_mean, scaler_scale, coef, intercept, feature_dim.

Usage:
  python scripts/export_probe_for_inference.py \
    --probe_dataset results/probe/probe_dataset.pt \
    --output results/probe/probe_inference.npz
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--probe_dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    d = torch.load(args.probe_dataset, weights_only=False)
    X = d["X"].numpy().astype(np.float32)
    y = d["y"].numpy().astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    clf = LogisticRegression(C=0.1, max_iter=2000,
                             class_weight="balanced", solver="lbfgs").fit(X_tr_s, y_tr)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        coef=clf.coef_[0].astype(np.float32),
        intercept=np.float32(clf.intercept_[0]),
        feature_dim=np.int32(X.shape[1]),
    )
    print(f"Exported probe to {args.output}")
    print(f"  feature_dim={X.shape[1]}")
    print(f"  coef[:5]={clf.coef_[0][:5]}")
    print(f"  intercept={clf.intercept_[0]:.4f}")
    print(f"  scaler_mean[:3]={scaler.mean_[:3]}")
    print(f"  scaler_scale[:3]={scaler.scale_[:3]}")


if __name__ == "__main__":
    main()
