#!/usr/bin/env python
# scripts/_export_logits_probe.py
"""
Helper for Viz 4 — train a LogisticRegression probe on raw router LOGITS
(rather than combine_weights, which is what `results/probe/probe_inference.npz`
was trained on) and export the inference pipeline as an NPZ.

This mirrors what `scripts/04_train_probe.py` does, but reads logits from
`results/gates_logits/` instead of combine_weights from `results/gates/`.

Output:
  results/probe/probe_inference_logits.npz
    keys: scaler_mean, scaler_scale, coef, intercept, feature_dim,
          auroc_holdout, auroc_cv_mean, auroc_cv_std
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.dataset_builder import GateDatasetBuilder
from src.models.tokenizer_loader import load_moe_llava_tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--captions_json",     default="results/captions/captions.json")
    p.add_argument("--logits_cache_dir",  default="results/gates_logits")
    p.add_argument("--model_path",        default="LanguageBind/MoE-LLaVA-StableLM-1.6B-4e")
    p.add_argument("--output_npz",        default="results/probe/probe_inference_logits.npz")
    p.add_argument("--n_experts", type=int, default=4)
    p.add_argument("--n_layers",  type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    print("[logits-probe] loading captions and tokenizer ...")
    with open(args.captions_json) as f:
        data = json.load(f)
    tok = load_moe_llava_tokenizer(args.model_path)
    builder = GateDatasetBuilder(
        n_experts=args.n_experts, n_layers=args.n_layers, tokenizer=tok,
    )

    print(f"[logits-probe] building dataset from {args.logits_cache_dir} ...")
    X, y = builder.build(data["results"], args.logits_cache_dir)
    X = X.numpy().astype(np.float32)
    y = y.numpy().astype(np.int64)
    print(f"[logits-probe] X={X.shape}  hall={int(y.sum())}  grounded={int((y == 0).sum())}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(C=0.1, max_iter=2000,
                             class_weight="balanced",
                             solver="lbfgs").fit(X_tr_s, y_tr)
    y_prob = clf.predict_proba(X_te_s)[:, 1]
    auroc_holdout = float(roc_auc_score(y_te, y_prob))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    cv_aucs = []
    X_full_s = scaler.transform(X)
    for tr_i, te_i in skf.split(X_full_s, y):
        c = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced",
                               solver="lbfgs").fit(X_full_s[tr_i], y[tr_i])
        cv_aucs.append(roc_auc_score(y[te_i], c.predict_proba(X_full_s[te_i])[:, 1]))
    cv_aucs = np.asarray(cv_aucs)

    out = {
        "scaler_mean":  scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "coef":         clf.coef_[0].astype(np.float32),
        "intercept":    np.asarray(clf.intercept_[0], dtype=np.float32),
        "feature_dim":  np.asarray(X.shape[1], dtype=np.int32),
        "auroc_holdout":  np.asarray(auroc_holdout, dtype=np.float32),
        "auroc_cv_mean":  np.asarray(float(cv_aucs.mean()), dtype=np.float32),
        "auroc_cv_std":   np.asarray(float(cv_aucs.std()),  dtype=np.float32),
    }
    Path(args.output_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_npz, **out)
    print(f"[logits-probe] AUROC holdout={auroc_holdout:.4f}  "
          f"CV={cv_aucs.mean():.4f} ± {cv_aucs.std():.3f}")
    print(f"[logits-probe] wrote {args.output_npz}")


if __name__ == "__main__":
    main()
