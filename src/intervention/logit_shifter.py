# src/intervention/logit_shifter.py
"""
Pre-softmax logit-shift intervention for MoE-LLaVA.

Different from α-scale on combine_weights:
  α-scale: keep top-2 unchanged; multiply expert e's combine_weight by α.
           Mass does NOT redistribute (row sum of combine_weights drops
           below 1 so the residual mix is attenuated overall).
  δ-shift: subtract δ from expert e's pre-softmax logit; re-do softmax + top-2.
           Mass redistributes — if e was barely top-2, it falls out and a
           different expert is selected.

Mathematical link: when top-k ranking is preserved, e's softmax probability
multiplies by approximately exp(−δ). To match α-scale's α=0.3 magnitude we
pick δ = -ln(0.3) ≈ 1.20.

Implementation: replace TopKGate.forward with a wrapper that
  1. computes fresh logits with the shift
  2. re-runs DeepSpeed top2gating with the modified logits
  3. returns (l_aux, combine_weights, dispatch_mask, exp_counts) as usual

DeepSpeed calls F.linear(input, self.wg.weight) directly (bypassing wg.forward),
so we cannot intercept the logits via a Linear hook — we must replace the gate's
forward method in full.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F


def alpha_to_delta(alpha: float) -> float:
    """Suppression-magnitude equivalence: combine_weights × α  ≈  logit − δ
    when top-k ranking is preserved. δ = −ln(α)."""
    if alpha <= 0:
        return float("inf")
    return -math.log(alpha)


class ExpertLogitShifter:
    """Logit-shift intervention. Subtracts `delta` from target experts'
    pre-softmax logits before the gate's top-k routing.

    Args:
      target_experts: list of FLAT expert indices, e.g. [4, 17, 47] for
                      MoE-LLaVA-StableLM-1.6B-4e where flat_idx = moe_layer_rank
                      * n_experts + expert_idx.
      delta:          scalar logit shift magnitude. delta=0 is no-op.
                      delta=−ln(0.3)≈1.20 matches α=0.3 in suppression magnitude.
      n_experts:      experts per MoE layer (4 for the 4e variants, 8 for 8e).
    """

    def __init__(self, target_experts: Iterable[int], delta: float,
                 n_experts: int = 4):
        self.target_experts = sorted(set(int(x) for x in target_experts))
        self.delta = float(delta)
        self.n_experts = int(n_experts)
        self._original_forwards: dict = {}

    # ---- target dispatch ----
    def _local_target_indices(self, moe_layer_rank: int) -> list[int]:
        """Return the per-layer expert indices (in [0, n_experts)) targeted at
        a given MoE-layer rank."""
        out = []
        for flat in self.target_experts:
            l, e = divmod(flat, self.n_experts)
            if l == moe_layer_rank:
                out.append(e)
        return out

    # ---- registration ----
    def register_on_model(self, model) -> "ExpertLogitShifter":
        """Find every TopKGate module under model.layers.*.mlp.deepspeed_moe.gate
        and replace its forward with the shifted version. The MoE-layer rank is
        the SEQUENTIAL index across MoE-layered transformer layers (some
        layers may be dense and have no gate).
        """
        gate_modules: list[tuple[int, "torch.nn.Module"]] = []
        for name, module in model.named_modules():
            if name.endswith(".mlp.deepspeed_moe.gate"):
                # parse the transformer-layer index from the name
                # name e.g. "model.layers.5.mlp.deepspeed_moe.gate"
                parts = name.split(".layers.")
                if len(parts) < 2:
                    continue
                tlayer = int(parts[1].split(".")[0])
                gate_modules.append((tlayer, module))

        gate_modules.sort(key=lambda x: x[0])
        n_wrapped = 0
        for moe_rank, (_, gate) in enumerate(gate_modules):
            local = self._local_target_indices(moe_rank)
            if not local:
                continue
            self._wrap(gate, local)
            n_wrapped += 1
        print(f"[ExpertLogitShifter] wrapped {n_wrapped} gates with delta={self.delta:.3f}, "
              f"targets={self.target_experts}")
        return self

    def _wrap(self, gate_module, local_targets: list[int]):
        original_forward = gate_module.forward
        delta = self.delta

        # Capture gate config
        capacity_factor = getattr(gate_module, "capacity_factor", 1.0)
        eval_capacity_factor = getattr(gate_module, "eval_capacity_factor",
                                       capacity_factor)
        min_capacity = getattr(gate_module, "min_capacity", 4)
        drop_tokens = getattr(gate_module, "drop_tokens", False)
        k = getattr(gate_module, "k", 2)

        def shifted_forward(input, used_token=None):
            # Compute the same logits DeepSpeed would compute, then shift.
            input_fp32 = input.float()
            shifted_logits = F.linear(
                input_fp32, gate_module.wg.weight.float(), bias=None
            )
            if local_targets:
                for e in local_targets:
                    shifted_logits[..., e] = shifted_logits[..., e] - delta

            # Re-do top-k routing with the shifted logits via DeepSpeed.
            # Import here so the import error (if any) surfaces at run time
            # with a clear traceback rather than at module-load time.
            from deepspeed.moe.sharded_moe import top1gating, top2gating

            cap_factor = capacity_factor if gate_module.training else eval_capacity_factor

            if k == 1:
                return top1gating(
                    shifted_logits, cap_factor, min_capacity, used_token,
                    noisy_gate_policy=None, drop_tokens=drop_tokens,
                    use_rts=True, use_tutel=False,
                )
            else:
                # top2gating signature in DeepSpeed >=0.10: (logits, cap_factor, min_capacity, drop_tokens, ...)
                # Some older versions: (logits, cap_factor, min_capacity)
                try:
                    return top2gating(
                        shifted_logits, cap_factor, min_capacity, drop_tokens
                    )
                except TypeError:
                    return top2gating(
                        shifted_logits, cap_factor, min_capacity
                    )

        self._original_forwards[gate_module] = original_forward
        gate_module.forward = shifted_forward

    # ---- cleanup ----
    def remove(self):
        for gate_module, original in self._original_forwards.items():
            gate_module.forward = original
        self._original_forwards.clear()
