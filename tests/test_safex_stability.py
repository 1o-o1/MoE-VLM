# tests/test_safex_stability.py
import torch
import numpy as np
from src.probing.safex_stability import ExpertStabilityAnalyzer

def test_hallucination_prone_experts():
    analyzer = ExpertStabilityAnalyzer(n_experts=4, n_layers=2)

    # Expert 0, layer 0: always activated for hallucinated tokens
    # gate shape: (n_tokens, n_experts_per_layer * n_layers)
    X_hal = torch.zeros(50, 8)
    X_hal[:, 0] = 0.9  # expert 0 of layer 0 dominates

    X_gnd = torch.zeros(50, 8)
    X_gnd[:, 1] = 0.9  # expert 1 of layer 0 dominates

    X = torch.cat([X_hal, X_gnd]).numpy()
    y = np.array([1] * 50 + [0] * 50)

    scores = analyzer.compute_hallucination_affinity(X, y)
    # expert 0 should have highest affinity for hallucination
    assert scores.argmax() == 0

def test_top_k_experts():
    analyzer = ExpertStabilityAnalyzer(n_experts=4, n_layers=2)
    X = np.random.rand(100, 8)
    y = (X[:, 0] > 0.5).astype(int)
    scores = analyzer.compute_hallucination_affinity(X, y)
    top_k = analyzer.top_k_hallucination_experts(scores, k=2)
    assert len(top_k) == 2
