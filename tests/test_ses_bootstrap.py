# tests/test_ses_bootstrap.py
"""
Tests for SAFEx-adapted SES bootstrap: per-expert pi = fraction of bootstraps
in which the expert appears in the top-k by HAS.
"""
import numpy as np

from src.probing.safex_stability import ExpertStabilityAnalyzer


def test_dominant_expert_has_pi_1():
    rng = np.random.default_rng(0)
    n_hal, n_gnd = 100, 200
    # 2 layers, 4 experts -> flat dim 8
    X = rng.uniform(0, 0.1, size=(n_hal + n_gnd, 8)).astype(np.float32)
    X[:n_hal, 0] = 0.95  # flat_idx 0 is hallucination-prone
    X[n_hal:, 0] = 0.01
    y = np.concatenate([np.ones(n_hal, int), np.zeros(n_gnd, int)])

    a = ExpertStabilityAnalyzer(n_experts=4, n_layers=2)
    pi = a.compute_ses_bootstrap(X, y, n_boot=200, top_k=3, seed=1)

    assert isinstance(pi, dict)
    assert pi[0] == 1.0
    # Pure noise experts must be well below threshold.
    assert pi[7] < 0.5


def test_bootstrap_is_deterministic_under_seed():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(50, 8)).astype(np.float32)
    y = rng.integers(0, 2, size=50)
    a = ExpertStabilityAnalyzer(n_experts=4, n_layers=2)
    pi1 = a.compute_ses_bootstrap(X, y, n_boot=100, top_k=3, seed=42)
    pi2 = a.compute_ses_bootstrap(X, y, n_boot=100, top_k=3, seed=42)
    assert pi1 == pi2


def test_pi_sums_to_top_k_times_boot():
    # Property: across all experts, the sum of counts must equal n_boot * top_k.
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(40, 6)).astype(np.float32)
    y = rng.integers(0, 2, size=40)
    a = ExpertStabilityAnalyzer(n_experts=3, n_layers=2)
    n_boot, top_k = 500, 2
    pi = a.compute_ses_bootstrap(X, y, n_boot=n_boot, top_k=top_k, seed=7)
    total = sum(pi.values()) * n_boot
    # Each pi[i] = count_i / n_boot; sum of count_i = n_boot * top_k.
    assert abs(total - n_boot * top_k) < 1e-6
