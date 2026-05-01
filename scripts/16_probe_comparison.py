#!/usr/bin/env python
# scripts/16_probe_comparison.py
"""
Compare three classifiers on the existing (X, y) gate-vector probe dataset:
  1. LogisticRegression (current baseline)
  2. LightGBM (boosted trees, captures non-linear interactions)
  3. MLP (sklearn neural net, smooth non-linear baseline)

All three use:
  - StratifiedKFold(5) cross-validation
  - The same 80/20 holdout split (random_state=42)
  - class_weight='balanced' wherever supported
  - threshold tuned on training fold to maximise F1

Writes:
  results/probe/comparison.json   (numbers for AUDIT § 6.1)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--probe_dataset", default="results/probe/probe_dataset.pt")
    p.add_argument("--output", default="results/probe/comparison.json")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _eval(name, fit_fn, X, y, seed):
    """Evaluate a classifier with holdout AUROC/F1 + 5-fold CV AUROC."""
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
        # rescale to [0,1] for fair threshold tuning
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
        y_prob_tr = (y_prob_tr - y_prob_tr.min()) / (y_prob_tr.max() - y_prob_tr.min() + 1e-9)

    # Tune threshold on train predictions to max F1
    prec, rec, thr = precision_recall_curve(y_tr, y_prob_tr)
    f1s = np.where((prec + rec) == 0, 0.0, 2 * prec * rec / (prec + rec + 1e-9))
    if len(thr) > 0:
        best_thr = float(thr[np.argmax(f1s[:-1])])
    else:
        best_thr = 0.5
    y_pred = (y_prob >= best_thr).astype(int)
    y_pred_default = (y_prob >= 0.5).astype(int)

    # 5-fold CV AUROC on the full dataset
    X_full_s = scaler.transform(X)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Build a fresh estimator each fold so state doesn't leak
    cv_aucs = []
    for tr_i, te_i in skf.split(X_full_s, y):
        c = fit_fn(X_full_s[tr_i], y[tr_i])
        if hasattr(c, "predict_proba"):
            p = c.predict_proba(X_full_s[te_i])[:, 1]
        else:
            p = c.decision_function(X_full_s[te_i])
        cv_aucs.append(roc_auc_score(y[te_i], p))
    cv_aucs = np.array(cv_aucs)

    return {
        "name": name,
        "auroc_holdout": float(roc_auc_score(y_te, y_prob)),
        "auroc_cv_mean": float(cv_aucs.mean()),
        "auroc_cv_std": float(cv_aucs.std()),
        "pr_auc_holdout": float(average_precision_score(y_te, y_prob)),
        "f1_tuned": float(f1_score(y_te, y_pred, zero_division=0)),
        "f1_default": float(f1_score(y_te, y_pred_default, zero_division=0)),
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "best_threshold": best_thr,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_hallucinated": int(y.sum()),
        "n_grounded": int((y == 0).sum()),
    }


def make_logreg(X, y):
    return LogisticRegression(C=0.1, max_iter=2000,
                              class_weight="balanced",
                              solver="lbfgs").fit(X, y)


def make_lgbm(X, y):
    pos = max(int((y == 0).sum() / max(int(y.sum()), 1)), 1)
    return lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=10,
        reg_alpha=0.1,
        reg_lambda=0.1,
        scale_pos_weight=pos,   # fights 10:1 imbalance
        random_state=42,
        verbose=-1,
    ).fit(X, y)


def make_mlp(X, y):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=1e-3,
        learning_rate_init=1e-3,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    ).fit(X, y)


def main():
    args = parse_args()
    d = torch.load(args.probe_dataset, weights_only=False)
    X = d["X"].numpy().astype(np.float32)
    y = d["y"].numpy().astype(np.int64)
    print(f"X={X.shape}  y={y.shape}  hall={int(y.sum())}  grounded={int((y == 0).sum())}")

    rows = [
        _eval("LogisticRegression", make_logreg, X, y, args.seed),
        _eval("LightGBM",           make_lgbm,   X, y, args.seed),
        _eval("MLP-64-32",          make_mlp,    X, y, args.seed),
    ]
    out = {"rows": rows, "input": str(args.probe_dataset)}

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    # Pretty print
    print()
    print(f"{'classifier':<22}{'AUROC (CV)':>14}{'AUROC (hold)':>16}{'PR-AUC':>10}{'F1':>8}")
    print("-" * 72)
    for r in rows:
        print(f"{r['name']:<22}"
              f"{r['auroc_cv_mean']:>10.4f} ± {r['auroc_cv_std']:.3f}"
              f"{r['auroc_holdout']:>16.4f}"
              f"{r['pr_auc_holdout']:>10.4f}"
              f"{r['f1_tuned']:>8.3f}")
    print()
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
