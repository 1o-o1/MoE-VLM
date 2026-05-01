# tests/test_linear_probe.py
import torch
from src.probing.linear_probe import HallucinationProbe

def test_probe_trains_and_reports_auroc():
    # Synthetic: hallucinated tokens have higher mean gate activation on expert 0
    n = 200
    X_hal = torch.zeros(n // 2, 32)
    X_hal[:, 0] = 1.0  # expert 0 dominates
    X_gnd = torch.zeros(n // 2, 32)
    X_gnd[:, 1] = 1.0  # expert 1 dominates

    X = torch.cat([X_hal, X_gnd])
    y = torch.cat([torch.ones(n // 2, dtype=torch.long),
                   torch.zeros(n // 2, dtype=torch.long)])

    probe = HallucinationProbe()
    metrics = probe.fit(X.numpy(), y.numpy(), test_size=0.2)

    assert metrics["auroc"] > 0.90
    assert "f1" in metrics
    assert "accuracy" in metrics

def test_probe_predict_proba():
    n = 100
    X = torch.rand(n, 32)
    y = (X[:, 0] > 0.5).long()
    probe = HallucinationProbe()
    probe.fit(X.numpy(), y.numpy(), test_size=0.2)
    proba = probe.predict_proba(X.numpy())
    assert proba.shape == (n, 2)
    assert (proba >= 0).all() and (proba <= 1).all()
