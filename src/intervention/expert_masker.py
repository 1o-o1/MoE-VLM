# src/intervention/expert_masker.py
"""
Hard-mask target experts by setting their router logits to -inf BEFORE the
top-k selection. The gating layer's own softmax + top-k then pick from the
remaining experts and re-normalize over them. Matches SAFEx's suppression
primitive (Lai et al., NeurIPS 2025, Eq. 7):

    "Assign a logit of -inf to each expert in the control set, equivalently
    removing them from the candidate set before normalization/selection.
    Re-normalization occurs on the pruned candidate set for Top-k routing."

Implementation: monkey-patch DeepSpeed TopKGate.forward on the target gate
modules. Restore on handle.remove() so the model can be re-used un-masked.

flat_idx encoding matches ExpertLogitScaler and GateDatasetBuilder:
    flat_idx = moe_layer_rank * n_experts + expert_idx_within_layer
"""
from __future__ import annotations

from typing import Callable

import torch


class _MonkeyPatchHandle:
    """Duck-typed to match torch.utils.hooks.RemovableHandle so callers can
    call `.remove()` on a list of returned handles uniformly."""

    def __init__(self, restore_fn: Callable[[], None]) -> None:
        self._restore = restore_fn
        self._removed = False

    def remove(self) -> None:
        if not self._removed:
            self._restore()
            self._removed = True


def _make_masked_forward(gate_mod, target_cols: list[int], large_neg: float) -> Callable:
    """
    Build a replacement for TopKGate.forward that injects -inf on target columns
    of the router logits, then hands off to the same top1/top2/topk gating fn
    that the original forward would use.
    """
    # Import lazily — test environments may not have deepspeed.
    from deepspeed.moe.sharded_moe import top1gating, top2gating, topkgating

    def masked_forward(input, used_token=None, use_tutel=False):
        input_fp32 = input.float()
        # NOTE: DeepSpeed TopKGate.forward also does input jittering when training.
        # We're in eval mode here (see moe_llava_wrapper.load), so we skip it.
        logits = torch.nn.functional.linear(
            input_fp32, weight=gate_mod.wg.weight.float(), bias=None
        )
        if target_cols:
            # In-place on fresh tensor (logits is the result of a linear, not a
            # tracked parameter), safe to mutate.
            logits[:, target_cols] = large_neg

        if gate_mod.k == 1:
            return top1gating(
                logits,
                gate_mod.capacity_factor if gate_mod.training else gate_mod.eval_capacity_factor,
                gate_mod.min_capacity,
                used_token,
                gate_mod.noisy_gate_policy if gate_mod.training else None,
                gate_mod.drop_tokens,
                gate_mod.use_rts,
                gate_mod.ep_group,
                use_tutel,
            )
        if gate_mod.k == 2:
            return top2gating(
                logits,
                gate_mod.capacity_factor if gate_mod.training else gate_mod.eval_capacity_factor,
                gate_mod.min_capacity,
                gate_mod.drop_tokens,
                gate_mod.ep_group,
                gate_mod.top2_2nd_expert_sampling,
            )
        return topkgating(
            logits,
            gate_mod.k,
            gate_mod.capacity_factor if gate_mod.training else gate_mod.eval_capacity_factor,
            gate_mod.min_capacity,
            gate_mod.drop_tokens,
            gate_mod.ep_group,
        )

    return masked_forward


class ExpertMasker:
    """
    Example:
        masker = ExpertMasker([4, 47, 17], n_experts=4)
        handles = masker.register_on_model(model)
        try:
            caption = model.generate(...)
        finally:
            for h in handles: h.remove()
    """

    def __init__(
        self,
        target_expert_flat_indices: list[int],
        n_experts: int = 4,
        large_neg: float = -1e30,
    ) -> None:
        self.target_expert_flat_indices = list(target_expert_flat_indices)
        self.n_experts = n_experts
        self.large_neg = large_neg

        # {moe_layer_rank: [expert_idx, ...]}
        self._layer_targets: dict[int, list[int]] = {}
        for flat in self.target_expert_flat_indices:
            lr = flat // n_experts
            ei = flat % n_experts
            self._layer_targets.setdefault(lr, []).append(ei)

    def register_on_model(self, model) -> list[_MonkeyPatchHandle]:
        handles: list[_MonkeyPatchHandle] = []
        gate_mods = sorted(
            [(name, mod) for name, mod in model.named_modules()
             if name.endswith(".mlp.deepspeed_moe.gate")],
            key=lambda x: x[0],
        )
        for moe_rank, (_name, gate_mod) in enumerate(gate_mods):
            if moe_rank not in self._layer_targets:
                continue
            cols = list(self._layer_targets[moe_rank])
            orig_forward = gate_mod.forward
            gate_mod.forward = _make_masked_forward(gate_mod, cols, self.large_neg)

            def _make_restore(gm=gate_mod, of=orig_forward):
                def _restore() -> None:
                    gm.forward = of
                return _restore

            handles.append(_MonkeyPatchHandle(_make_restore()))
        return handles

    # --- Introspection helpers (used by the sweep script for logging) ---
    @property
    def layer_targets(self) -> dict[int, list[int]]:
        return dict(self._layer_targets)
