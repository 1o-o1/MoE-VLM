# src/intervention/logit_scaler.py
"""
Training-free hallucination mitigation: suppress hallucination-prone experts by
scaling their combine_weights in TopKGate output (output[1]).

flat_idx encoding matches GateDatasetBuilder: the i-th MoE layer (in sorted order
of gate-module names) contributes n_experts consecutive indices, so
  flat_idx = moe_layer_rank * n_experts + expert_idx_within_layer
"""
import torch
from typing import Optional


class ExpertLogitScaler:
    def __init__(self, target_expert_flat_indices: list[int],
                 scale_factor: float = 0.3,
                 n_experts: int = 4):
        self.target_expert_flat_indices = target_expert_flat_indices
        self.scale_factor = scale_factor
        self.n_experts = n_experts

        # Pre-group: {moe_layer_rank: [expert_idx, ...]}
        self._layer_targets: dict[int, list[int]] = {}
        for flat in target_expert_flat_indices:
            lr = flat // n_experts
            ei = flat % n_experts
            self._layer_targets.setdefault(lr, []).append(ei)

    def register_on_model(self, model) -> list:
        """
        Register forward hooks on each TopKGate (model.layers.N.mlp.deepspeed_moe.gate).
        TopKGate.forward returns (l_aux, combine_weights, dispatch_mask, exp_counts);
        we scale combine_weights[:, target_expert, :] by scale_factor.

        DeepSpeed calls F.linear(input, wg.weight) directly, so hooks on wg.forward()
        never fire — we must hook TopKGate itself.
        """
        hooks = []
        # Collect and sort gate modules by name (preserves layer order)
        gate_mods = sorted(
            [(name, mod) for name, mod in model.named_modules()
             if name.endswith(".mlp.deepspeed_moe.gate")],
            key=lambda x: x[0],
        )
        for moe_rank, (name, gate_mod) in enumerate(gate_mods):
            if moe_rank not in self._layer_targets:
                continue
            expert_cols = list(self._layer_targets[moe_rank])
            sf = self.scale_factor

            def make_hook(cols, scale):
                def hook(mod, inp, out):
                    # out = (l_aux, combine_weights, dispatch_mask, exp_counts)
                    # combine_weights shape: [tokens, n_experts, capacity]
                    l_aux, cw, dm, ec = out
                    cw_scaled = cw.clone()
                    for col in cols:
                        cw_scaled[:, col, :] *= scale
                    return (l_aux, cw_scaled, dm, ec)
                return hook

            hooks.append(gate_mod.register_forward_hook(make_hook(expert_cols, sf)))

        return hooks
