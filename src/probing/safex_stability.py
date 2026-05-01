# src/probing/safex_stability.py
"""
SAFEx-adapted stability analysis for hallucination.

Hallucination Affinity Score (HAS) for expert e:
  HAS(e) = mean(gate_e | y=1) - mean(gate_e | y=0)
A positive HAS means expert e fires more on hallucinated tokens.
High |HAS| experts are "hallucination-prone" (positive) or "grounding" (negative).
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class ExpertAffinityResult:
    expert_idx: int
    layer_idx: int
    has_score: float
    mean_hal: float
    mean_gnd: float


class ExpertStabilityAnalyzer:
    def __init__(self, n_experts: int, n_layers: int):
        self.n_experts = n_experts
        self.n_layers = n_layers

    def compute_hallucination_affinity(
        self, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        X: (n_tokens, n_layers * n_experts) gate weight matrix
        y: (n_tokens,) binary labels (1=hallucinated, 0=grounded)
        Returns: HAS scores shape (n_layers * n_experts,)
        """
        hal_mask = y == 1
        gnd_mask = y == 0
        mean_hal = X[hal_mask].mean(axis=0) if hal_mask.sum() > 0 else np.zeros(X.shape[1])
        mean_gnd = X[gnd_mask].mean(axis=0) if gnd_mask.sum() > 0 else np.zeros(X.shape[1])
        return mean_hal - mean_gnd

    def top_k_hallucination_experts(
        self, has_scores: np.ndarray, k: int = 10
    ) -> list[ExpertAffinityResult]:
        """Return top-k experts by positive HAS (most hallucination-prone)."""
        top_idx = np.argsort(has_scores)[::-1][:k]
        results = []
        for flat_idx in top_idx:
            layer_idx = flat_idx // self.n_experts
            expert_idx = flat_idx % self.n_experts
            results.append(ExpertAffinityResult(
                expert_idx=int(expert_idx),
                layer_idx=int(layer_idx),
                has_score=float(has_scores[flat_idx]),
                mean_hal=0.0,  # filled by caller if needed
                mean_gnd=0.0,
            ))
        return results

    def compute_stability(
        self, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        SAFEx stability: std of gate weights within each class.
        Low std = stable = expert encodes specific content.
        Returns stability per expert for hallucinated class.
        """
        hal_mask = y == 1
        if hal_mask.sum() < 2:
            return np.ones(X.shape[1])
        return X[hal_mask].std(axis=0)

    def compute_ses_bootstrap(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_boot: int = 1000,
        top_k: int = 10,
        seed: int = 0,
    ) -> dict[int, float]:
        """
        SAFEx-adapted Stability-under-Resampling (SES).

        Resample the token rows of X/y with replacement `n_boot` times.
        For each draw, compute HAS on the resampled set and take the top_k
        flat indices by HAS. Return {flat_idx: pi} where pi is the fraction
        of draws in which the index appears in the top_k.

        Property: sum(pi) * n_boot == n_boot * top_k  (each draw contributes
        exactly top_k counts).
        """
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        d = X.shape[1]
        counts = np.zeros(d, dtype=np.int64)
        all_idx = np.arange(n)
        for _ in range(n_boot):
            idx = rng.choice(all_idx, size=n, replace=True)
            Xi, yi = X[idx], y[idx]
            has = self.compute_hallucination_affinity(Xi, yi)
            top = np.argsort(has)[::-1][:top_k]
            counts[top] += 1
        pi = counts.astype(np.float64) / n_boot
        return {int(i): float(pi[i]) for i in range(d)}
