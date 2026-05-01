# tests/test_intervention.py
import torch

from src.intervention.logit_scaler import ExpertLogitScaler


class _FakeGate(torch.nn.Module):
    """Stand-in for DeepSpeed TopKGate. Returns (l_aux, combine_weights, dispatch_mask, exp_counts)."""

    def __init__(self, tokens: int, n_experts: int, capacity: int):
        super().__init__()
        self.tokens = tokens
        self.n_experts = n_experts
        self.capacity = capacity

    def forward(self, x):  # noqa: ARG002
        l_aux = torch.tensor(0.0)
        cw = torch.ones(self.tokens, self.n_experts, self.capacity)
        dm = torch.ones(self.tokens, self.n_experts, self.capacity)
        ec = torch.ones(self.n_experts)
        return l_aux, cw, dm, ec


class _FakeMLP(torch.nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.deepspeed_moe = torch.nn.Module()
        self.deepspeed_moe.gate = gate


class _FakeLayer(torch.nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.mlp = _FakeMLP(gate)


class _FakeModel(torch.nn.Module):
    def __init__(self, n_moe_layers: int, n_experts: int):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_FakeLayer(_FakeGate(4, n_experts, 2)) for _ in range(n_moe_layers)]
        )


def _run_one_layer(model, layer_idx: int) -> torch.Tensor:
    """Call one fake gate's forward and return its combine_weights."""
    gate = model.layers[layer_idx].mlp.deepspeed_moe.gate
    l_aux, cw, dm, ec = gate(torch.zeros(1))
    return cw


def test_scaler_scales_only_target_layer_and_expert():
    n_experts = 4
    model = _FakeModel(n_moe_layers=3, n_experts=n_experts)

    # Target expert 2 on moe_rank 1 only => flat_idx = 1 * 4 + 2 = 6
    scaler = ExpertLogitScaler(
        target_expert_flat_indices=[6], scale_factor=0.1, n_experts=n_experts
    )
    hooks = scaler.register_on_model(model)

    cw0 = _run_one_layer(model, 0)
    cw1 = _run_one_layer(model, 1)
    cw2 = _run_one_layer(model, 2)

    for h in hooks:
        h.remove()

    # Only layer 1 expert 2 scaled
    assert torch.allclose(cw0, torch.ones_like(cw0))
    assert torch.allclose(cw2, torch.ones_like(cw2))
    # layer 1: expert 2 -> 0.1, others unchanged
    expected1 = torch.ones_like(cw1)
    expected1[:, 2, :] = 0.1
    assert torch.allclose(cw1, expected1)


def test_scale_factor_zero_eliminates_expert():
    n_experts = 4
    model = _FakeModel(n_moe_layers=2, n_experts=n_experts)
    scaler = ExpertLogitScaler(
        target_expert_flat_indices=[3], scale_factor=0.0, n_experts=n_experts
    )
    hooks = scaler.register_on_model(model)

    cw0 = _run_one_layer(model, 0)
    for h in hooks:
        h.remove()

    # flat_idx 3 -> moe_rank 0, expert 3 => col 3 should be zero
    assert torch.allclose(cw0[:, 3, :], torch.zeros_like(cw0[:, 3, :]))
    # Other experts untouched
    for e in (0, 1, 2):
        assert torch.allclose(cw0[:, e, :], torch.ones_like(cw0[:, e, :]))
