# src/probing/linear_probe.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler


class HallucinationProbe:
    def __init__(self, C: float = 0.1, max_iter: int = 2000):
        # Lower C = stronger regularization, better for few positive examples
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced",
                                      solver="lbfgs")
        self._threshold = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> dict:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        X_tr_s = self.scaler.fit_transform(X_tr)
        X_te_s = self.scaler.transform(X_te)
        self.clf.fit(X_tr_s, y_tr)

        y_prob = self.clf.predict_proba(X_te_s)[:, 1]

        # Tune threshold on training set to maximise F1
        y_prob_tr = self.clf.predict_proba(X_tr_s)[:, 1]
        prec, rec, threshs = precision_recall_curve(y_tr, y_prob_tr)
        f1s = np.where((prec + rec) == 0, 0.0,
                       2 * prec * rec / (prec + rec + 1e-9))
        if len(threshs) > 0:
            self._threshold = float(threshs[np.argmax(f1s[:-1])])
        else:
            self._threshold = 0.5

        y_pred = (y_prob >= self._threshold).astype(int)
        y_pred_default = (y_prob >= 0.5).astype(int)

        # Cross-validation AUROC (more reliable with small positives)
        skf = StratifiedKFold(n_splits=min(5, int(y.sum())), shuffle=True, random_state=42)
        cv = cross_validate(
            LogisticRegression(C=self.clf.C, max_iter=self.clf.max_iter,
                               class_weight="balanced", solver="lbfgs"),
            self.scaler.transform(X), y,
            scoring="roc_auc", cv=skf, return_train_score=False,
        )

        return {
            "auroc": roc_auc_score(y_te, y_prob),
            "auroc_cv_mean": float(cv["test_score"].mean()),
            "auroc_cv_std": float(cv["test_score"].std()),
            "f1": f1_score(y_te, y_pred, zero_division=0),
            "f1_default_thresh": f1_score(y_te, y_pred_default, zero_division=0),
            "threshold": self._threshold,
            "accuracy": accuracy_score(y_te, y_pred),
            "n_train": len(y_tr),
            "n_test": len(y_te),
            "n_hallucinated": int(y.sum()),
            "n_grounded": int((y == 0).sum()),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def get_hallucination_expert_weights(self) -> np.ndarray:
        """Coefficients for the hallucinated class (label=1)."""
        return self.clf.coef_[0]
