#!/usr/bin/env python
# scripts/26_logit_probe_compare.py
"""
Probe ablation: combine_weights vs raw logits vs concat (96-d).

Builds three probe datasets from the SAME captions but different cached
routing tensors:
  combine_weights cache  → results/gates/<image_id>.pt        (existing)
  router_logits cache    → results/gates_logits/<image_id>.pt (new, scripts/25)

For each feature representation, runs LogReg / LightGBM / MLP head-to-head
(reuses the math in scripts/16_probe_comparison.py, but on three input matrices
this time) and writes a single comparison JSON.

Output:
  results/probe/logit_ablation.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

from src.data.dataset_builder import GateDatasetBuilder
from src.models.tokenizer_loader import load_moe_llava_tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--captions_json",     required=True)
    p.add_argument("--combine_cache_dir", required=True,
                   help="path to results/gates (existing combine_weights)")
    p.add_argument("--logits_cache_dir",  required=True,
                   help="path to results/gates_logits (from scripts/25)")
    p.add_argument("--model_path",        required=True)
    p.add_argument("--output",            default="results/probe/logit_ablation.json")
    p.add_argument("--n_experts", type=int, default=4)
    p.add_argument("--n_layers",  type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _eval(name, fit_fn, X, y, seed):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = fit_fn(X_tr_s, y_tr)
    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X_te_s)[:, 1]
        y_prob_tr = clf.predict_proba(X_tr_s)[:, 1]
    else:
        y_prob = clf.decision_function(X_te_s)
        y_prob_tr = clf.decision_function(X_tr_s)
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
        y_prob_tr = (y_prob_tr - y_prob_tr.min()) / (y_prob_tr.max() - y_prob_tr.min() + 1e-9)

    prec, rec, thr = precision_recall_curve(y_tr, y_prob_tr)
    f1s = np.where((prec + rec) == 0, 0.0, 2 * prec * rec / (prec + rec + 1e-9))
    best_thr = float(thr[np.argmax(f1s[:-1])]) if len(thr) > 0 else 0.5
    y_pred = (y_prob >= best_thr).astype(int)
    y_pred_default = (y_prob >= 0.5).astype(int)

    X_full_s = scaler.transform(X)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_aucs = []
    for tr_i, te_i in skf.split(X_full_s, y):
        c = fit_fn(X_full_s[tr_i], y[tr_i])
        p = (c.predict_proba(X_full_s[te_i])[:, 1]
             if hasattr(c, "predict_proba")
             else c.decision_function(X_full_s[te_i]))
        cv_aucs.append(roc_auc_score(y[te_i], p))
    cv_aucs = np.array(cv_aucs)
    return {
        "name": name,
        "auroc_cv_mean": float(cv_aucs.mean()),
        "auroc_cv_std":  float(cv_aucs.std()),
        "auroc_holdout": float(roc_auc_score(y_te, y_prob)),
        "pr_auc_holdout": float(average_precision_score(y_te, y_prob)),
        "f1_tuned": float(f1_score(y_te, y_pred, zero_division=0)),
        "f1_default": float(f1_score(y_te, y_pred_default, zero_division=0)),
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "n_features": int(X.shape[1]),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


def make_logreg(X, y):
    return LogisticRegression(C=0.1, max_iter=2000,
                              class_weight="balanced",
                              solver="lbfgs").fit(X, y)


def make_lgbm(X, y):
    pos = max(int((y == 0).sum() / max(int(y.sum()), 1)), 1)
    return lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=10, reg_alpha=0.1, reg_lambda=0.1,
        scale_pos_weight=pos, random_state=42, verbose=-1,
    ).fit(X, y)


def make_mlp(X, y):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
        learning_rate_init=1e-3, max_iter=400, early_stopping=True,
        validation_fraction=0.15, random_state=42,
    ).fit(X, y)


def _build_X_y_paired(captions_json, combine_dir, logits_dir,
                       model_path, n_experts, n_layers):
    """Build (X_combine, X_logits, y) with rows aligned per-image. For each
    image we cap at min(rows_combine, rows_logits) so that the i-th row of all
    three arrays refers to the same (image, decode_step). Different runs may
    have produced 1 fewer token for some images (DeepSpeed top-k tie-breaking
    + CUDA attention nondeterminism), hence this paired alignment instead of
    two independent builds."""
    import os
    import torch as _torch
    from src.data.dataset_builder import GateDatasetBuilder as _Builder
    with open(captions_json) as f:
        data = json.load(f)
    tok = load_moe_llava_tokenizer(model_path)
    builder = _Builder(n_experts=n_experts, n_layers=n_layers, tokenizer=tok)

    Xc_list, Xl_list, y_list = [], [], []
    for record in data["results"]:
        c_path = os.path.join(combine_dir, f"{record['image_id']}.pt")
        l_path = os.path.join(logits_dir,  f"{record['image_id']}.pt")
        if not (os.path.exists(c_path) and os.path.exists(l_path)):
            continue
        gates_c = _torch.load(c_path, map_location="cpu")
        gates_l = _torch.load(l_path, map_location="cpu")

        # Sanity: same layer-key set
        keys = sorted(set(gates_c.keys()) & set(gates_l.keys()))
        if not keys:
            continue
        # Cap each layer's row count to the per-image min across (combine, logits)
        n_rows = min(min(gates_c[k].shape[0] for k in keys),
                     min(gates_l[k].shape[0] for k in keys))
        if n_rows <= 0:
            continue
        # Truncate
        gates_c_trunc = {k: gates_c[k][:n_rows] for k in keys}
        gates_l_trunc = {k: gates_l[k][:n_rows] for k in keys}
        # Use the builder's per-record alignment to apply CHAIR labels
        X_c, y_c = builder.build_from_gates(record, gates_c_trunc)
        X_l, y_l = builder.build_from_gates(record, gates_l_trunc)
        # Take the intersection: rows where both produced features. The builder
        # skips neutral tokens, so y_c and y_l should agree for the same record
        # given identical truncation.
        n_keep = min(X_c.shape[0], X_l.shape[0])
        if n_keep == 0:
            continue
        Xc_list.append(X_c[:n_keep])
        Xl_list.append(X_l[:n_keep])
        y_list.append(y_c[:n_keep])
    if not Xc_list:
        raise RuntimeError("No paired (combine, logits) records loaded.")
    Xc = _torch.cat(Xc_list, dim=0).numpy().astype(np.float32)
    Xl = _torch.cat(Xl_list, dim=0).numpy().astype(np.float32)
    y  = _torch.cat(y_list,  dim=0).numpy().astype(np.int64)
    return Xc, Xl, y


def _build_X_y(captions_json, cache_dir, model_path, n_experts, n_layers):
    with open(captions_json) as f:
        data = json.load(f)
    tok = load_moe_llava_tokenizer(model_path)
    builder = GateDatasetBuilder(
        n_experts=n_experts, n_layers=n_layers, tokenizer=tok,
    )
    X, y = builder.build(data["results"], cache_dir)
    return X.numpy().astype(np.float32), y.numpy().astype(np.int64)


def _run_three(label, X, y, seed):
    print(f"\n=== {label}  X={X.shape}  hall={int(y.sum())}  grounded={int((y == 0).sum())}")
    rows = [
        _eval(f"{label}/LogReg",   make_logreg, X, y, seed),
        _eval(f"{label}/LightGBM", make_lgbm,   X, y, seed),
        _eval(f"{label}/MLP",      make_mlp,    X, y, seed),
    ]
    for r in rows:
        print(f"  {r['name']:<24}  AUROC CV={r['auroc_cv_mean']:.4f}±{r['auroc_cv_std']:.3f}"
              f"  hold={r['auroc_holdout']:.4f}  PR-AUC={r['pr_auc_holdout']:.4f}")
    return rows


def main():
    args = parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print("[paired] loading combine_weights + logits features (per-image aligned) ...")
    X_c, X_l, y_c = _build_X_y_paired(
        args.captions_json, args.combine_cache_dir, args.logits_cache_dir,
        args.model_path, args.n_experts, args.n_layers,
    )
    print(f"[paired] X_combine={X_c.shape}  X_logits={X_l.shape}  y={y_c.shape}  hall={int(y_c.sum())}")
    X_concat = np.concatenate([X_c, X_l], axis=1)

    out = {
        "n_total": int(X_c.shape[0]),
        "n_hallucinated": int(y_c.sum()),
        "n_grounded":     int((y_c == 0).sum()),
        "rows": []
    }
    out["rows"].extend(_run_three("combine_weights", X_c,      y_c, args.seed))
    out["rows"].extend(_run_three("router_logits",   X_l,      y_c, args.seed))
    out["rows"].extend(_run_three("concat_96d",      X_concat, y_c, args.seed))

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
