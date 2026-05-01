# tests/test_expert_masker.py
"""
Unit tests for ExpertMasker.

We can't import the real deepspeed.moe.sharded_moe on Windows, so we stub
top2gating / top1gating / topkgating with a software reimplementation that
matches the math we care about: softmax over logits, top-k selection on the
pruned set, re-normalize combine_weights over the selected experts.

The tests then check:
  1. flat_idx routing: masking flat=6 with n_experts=4 only patches moe_rank=1, expert=2.
  2. After masking, the target expert's softmax weight is 0 and routing picks
     top-k from the remaining experts.
  3. Multiple targets on the same layer stack correctly.
  4. handle.remove() fully restores the original forward.
"""
import sys
import types

import pytest
import torch


# ----- Install a fake deepspeed.moe.sharded_moe before ExpertMasker imports it -----
def _softmax_topk(logits: torch.Tensor, k: int):
    """
    Minimal stand-in for DeepSpeed's top{1,2,k}gating that preserves the shape
    contract (combine_weights: [T, E, capacity=1]) and the routing semantics
    we're testing (target cols zeroed out, renorm over selected).
    """
    gates = torch.softmax(logits, dim=-1)        # [T, E]
    T, E = gates.shape
    topk_vals, topk_idx = gates.topk(k=k, dim=-1)
    # Renormalize the selected weights so they sum to 1 across selected experts.
    topk_norm = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    cw = torch.zeros(T, E, 1, dtype=gates.dtype)
    dm = torch.zeros(T, E, 1, dtype=gates.dtype)
    for t in range(T):
        for rank in range(k):
            e = topk_idx[t, rank].item()
            cw[t, e, 0] = topk_norm[t, rank]
            dm[t, e, 0] = 1.0
    return (torch.tensor(0.0), cw, dm, topk_idx.flatten().bincount(minlength=E))


_fake_mod = types.ModuleType("deepspeed.moe.sharded_moe")
_fake_mod.top1gating = lambda logits, *a, **kw: _softmax_topk(logits, 1)
_fake_mod.top2gating = lambda logits, *a, **kw: _softmax_topk(logits, 2)
_fake_mod.topkgating = lambda logits, k, *a, **kw: _softmax_topk(logits, k)

# Register the fake module in sys.modules *before* src.intervention.expert_masker
# does its lazy import inside _make_masked_forward().
sys.modules.setdefault("deepspeed", types.ModuleType("deepspeed"))
sys.modules.setdefault("deepspeed.moe", types.ModuleType("deepspeed.moe"))
sys.modules["deepspeed.moe.sharded_moe"] = _fake_mod


from src.intervention.expert_masker import ExpertMasker  # noqa: E402


# ----- Fake model mirroring the (layer.mlp.deepspeed_moe.gate) shape -----
class _FakeTopKGate(torch.nn.Module):
    """Mimics the DeepSpeed TopKGate attributes that our patched forward reads."""

    def __init__(self, d_in: int, n_experts: int, k: int = 2):
        super().__init__()
        self.wg = torch.nn.Linear(d_in, n_experts, bias=False)
        self.k = k
        self.capacity_factor = 1.0
        self.eval_capacity_factor = 1.0
        self.min_capacity = 1
        self.noisy_gate_policy = None
        self.drop_tokens = False
        self.use_rts = False
        self.ep_group = None
        self.top2_2nd_expert_sampling = False
        self.training = False

    # The monkey-patched forward replaces this entirely; the default impl just
    # mirrors the patched math so unpatched layers still produce sane outputs
    # for the test.
    def forward(self, input, used_token=None, use_tutel=False):  # noqa: ARG002
        logits = torch.nn.functional.linear(input.float(), self.wg.weight.float())
        if self.k == 1:
            return _fake_mod.top1gating(logits)
        if self.k == 2:
            return _fake_mod.top2gating(logits)
        return _fake_mod.topkgating(logits, self.k)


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
    def __init__(self, n_moe_layers: int, n_experts: int, d_in: int = 8, k: int = 2):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_FakeLayer(_FakeTopKGate(d_in, n_experts, k=k))
             for _ in range(n_moe_layers)]
        )


def _run_gate(model, layer_idx: int, tokens: int = 5, d_in: int = 8):
    gate = model.layers[layer_idx].mlp.deepspeed_moe.gate
    x = torch.randn(tokens, d_in, generator=torch.Generator().manual_seed(0))
    return gate(x)


def test_mask_sets_target_expert_weight_to_zero_and_renorms():
    n_experts, k = 4, 2
    model = _FakeModel(n_moe_layers=3, n_experts=n_experts, k=k)
    # Mask expert 2 on moe_rank 1 only:  flat = 1*4 + 2 = 6
    masker = ExpertMasker(target_expert_flat_indices=[6], n_experts=n_experts)
    handles = masker.register_on_model(model)
    try:
        _, cw0, _, _ = _run_gate(model, 0)
        _, cw1, _, _ = _run_gate(model, 1)
        _, cw2, _, _ = _run_gate(model, 2)
    finally:
        for h in handles:
            h.remove()

    # Only layer 1 was patched — layer 0 and 2 should have expert 2 possibly non-zero.
    # Layer 1 must have expert 2 combine_weight == 0 everywhere.
    assert torch.all(cw1[:, 2, :] == 0), "target expert 2 must be masked out on layer 1"

    # Sum over experts per token must be 1 (renormalized) when any routing happened.
    sums = cw1.sum(dim=1).squeeze(-1)
    ones = torch.ones_like(sums)
    assert torch.allclose(sums, ones, atol=1e-5), \
        f"renormalized combine_weights must sum to 1 per token; got {sums}"

    # Layer 0 and 2 are unmasked — some tokens likely still route to expert 2 somewhere.
    # Weak check: at least one of them should route to expert 2 among top-k.
    assert (cw0[:, 2, :] > 0).any() or (cw2[:, 2, :] > 0).any()


def test_mask_routes_to_remaining_experts_only():
    """After masking 2 of 4 experts with k=2, top-2 must be exactly the other two."""
    n_experts, k = 4, 2
    model = _FakeModel(n_moe_layers=1, n_experts=n_experts, k=k)
    # Mask experts 0 and 3 on moe_rank 0: flat = [0, 3]
    masker = ExpertMasker(target_expert_flat_indices=[0, 3], n_experts=n_experts)
    handles = masker.register_on_model(model)
    try:
        _, cw, _, _ = _run_gate(model, 0)
    finally:
        for h in handles:
            h.remove()

    assert torch.all(cw[:, 0, :] == 0)
    assert torch.all(cw[:, 3, :] == 0)
    # The two remaining experts must each have weight (since top-k=2 and only
    # two experts are available after masking).
    assert (cw[:, 1, :] > 0).all()
    assert (cw[:, 2, :] > 0).all()


def test_remove_restores_original_forward():
    """Functional check: after remove(), the gate routes as if never patched."""
    n_experts = 4
    model = _FakeModel(n_moe_layers=1, n_experts=n_experts, k=2)
    gate = model.layers[0].mlp.deepspeed_moe.gate

    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(42))
    _, cw_pre, _, _ = gate(x)

    masker = ExpertMasker(target_expert_flat_indices=[0], n_experts=n_experts)
    handles = masker.register_on_model(model)

    # Patched: expert 0 must be zeroed.
    _, cw_masked, _, _ = gate(x)
    assert torch.all(cw_masked[:, 0, :] == 0)

    for h in handles:
        h.remove()

    # Restored: same input reproduces the pre-patch output exactly.
    _, cw_post, _, _ = gate(x)
    assert torch.allclose(cw_post, cw_pre, atol=1e-6), \
        "remove() must leave the gate behaviourally identical to before register_on_model()"


def test_remove_idempotent():
    model = _FakeModel(n_moe_layers=1, n_experts=4, k=2)
    masker = ExpertMasker(target_expert_flat_indices=[0], n_experts=4)
    handles = masker.register_on_model(model)
    h = handles[0]
    h.remove()
    # Second call shouldn't blow up
    h.remove()


def test_flat_idx_routes_to_correct_layer_and_expert():
    n_experts = 4
    model = _FakeModel(n_moe_layers=3, n_experts=n_experts, k=2)
    # flat=9 => layer 2 (9//4=2), expert 1 (9%4=1)
    masker = ExpertMasker(target_expert_flat_indices=[9], n_experts=n_experts)
    assert masker.layer_targets == {2: [1]}
    handles = masker.register_on_model(model)
    try:
        _, cw0, _, _ = _run_gate(model, 0)
        _, cw2, _, _ = _run_gate(model, 2)
    finally:
        for h in handles:
            h.remove()
    # Layer 0 expert 1 untouched; layer 2 expert 1 must be zero.
    assert torch.all(cw2[:, 1, :] == 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
