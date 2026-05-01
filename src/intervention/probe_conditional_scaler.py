# src/intervention/probe_conditional_scaler.py
"""
Probe-conditional α-scale intervention.

Different from the unconditional ExpertLogitScaler: this one only suppresses
target experts on tokens that the trained gate-vector probe flags as
hallucinated. Tokens the probe says are safe pass through unchanged.

Why this is the right "different place" given the new logit-vs-combine_weights
ablation: the probe carries hallucination signal at AUROC up to 0.86. Using
it as a token-level gate at inference time directly addresses the n_broken=8
captions where blanket α=0.3 introduced new hallucinations on tokens that
weren't going to hallucinate anyway.

Design (option (a) from the plan):
  1. Hook every MoE gate. Each hook accumulates a per-token partial probe
     score using only its layer's slice of the LogReg coefficient vector.
  2. The score is computed in StandardScaler-normalized space, matching how
     the probe was trained (`scripts/export_probe_for_inference.py`).
  3. At the LAST MoE layer, the partial scores have summed across all 12
     layers; the probe's intercept is added; the result is sigmoid'd to a
     probability.
  4. Tokens with prob > threshold get α-scaled at this layer's target
     experts. Tokens below threshold pass through.
  5. At earlier MoE layers, suppression is applied UNCONDITIONALLY (blanket)
     because we cannot evaluate the full-12-layer probe until L11 has run.
     This is the "all-layers blanket + last-layer conditional" variant.

A reset() method clears the per-token state between forward passes.
"""
from __future__ import annotations

import numpy as np
import torch


class ProbeConditionalScaler:
    """Token-level conditional α-scale on combine_weights.

    Args:
      target_expert_flat_indices: SES target set, e.g. [4, 17, 47].
      scale_factor: α applied when probe score > threshold.
      probe_inference_npz: path to the file written by
                           scripts/export_probe_for_inference.py.
                           Keys: scaler_mean[F], scaler_scale[F], coef[F],
                                 intercept (scalar), feature_dim.
      threshold: probability threshold for "this token is hallucinated";
                 0.5 is the LogReg default with class_weight=balanced.
      n_experts: experts per MoE layer.
    """

    def __init__(self,
                 target_expert_flat_indices: list[int],
                 scale_factor: float,
                 probe_inference_npz: str,
                 threshold: float = 0.5,
                 n_experts: int = 4):
        self.target_expert_flat_indices = list(target_expert_flat_indices)
        self.scale_factor = float(scale_factor)
        self.threshold = float(threshold)
        self.n_experts = int(n_experts)

        # Load probe pipeline as float32 numpy, convert to torch lazily on
        # first hook fire so the device matches the model.
        data = np.load(probe_inference_npz)
        self._scaler_mean_np = data["scaler_mean"].astype(np.float32)
        self._scaler_scale_np = data["scaler_scale"].astype(np.float32)
        self._coef_np = data["coef"].astype(np.float32)
        self._intercept = float(data["intercept"])
        self._feature_dim = int(data["feature_dim"])
        self._n_moe_layers = self._feature_dim // self.n_experts

        # Shared state across hooks within ONE forward pass; reset by the
        # first MoE layer's hook on each new pass (detected by
        # state["seen"] reaching n_moe_layers and then the next L0 firing).
        self._state: dict = {"seen": 0, "partial_score": None,
                             "device": None, "dtype": None}

        # Per-flat-idx target lookup for fast inner loops.
        self._layer_targets: dict[int, list[int]] = {}
        for flat in self.target_expert_flat_indices:
            lr = flat // self.n_experts
            ei = flat % self.n_experts
            self._layer_targets.setdefault(lr, []).append(ei)

        # Hook handles for cleanup
        self._hooks: list = []

    # ---------- registration ----------

    def register_on_model(self, model) -> "ProbeConditionalScaler":
        """Register a hook on every TopKGate. The hook for each MoE layer
        accumulates the partial probe score and (at the last layer)
        evaluates the threshold to decide which tokens get suppressed."""
        gate_mods = sorted(
            [(name, mod) for name, mod in model.named_modules()
             if name.endswith(".mlp.deepspeed_moe.gate")],
            key=lambda x: x[0],
        )
        if len(gate_mods) != self._n_moe_layers:
            print(f"[probe-cond] WARNING: model has {len(gate_mods)} MoE layers "
                  f"but probe expected {self._n_moe_layers}. Falling back to "
                  f"blanket α-scale (no per-token gating).")

        n_registered = 0
        for moe_rank, (name, gate_mod) in enumerate(gate_mods):
            local_targets = self._layer_targets.get(moe_rank, [])
            is_last = (moe_rank == len(gate_mods) - 1)
            self._hooks.append(
                gate_mod.register_forward_hook(
                    self._make_hook(moe_rank, local_targets, is_last)
                )
            )
            n_registered += 1
        print(f"[probe-cond] registered {n_registered} gate hooks; "
              f"targets={self.target_expert_flat_indices} alpha={self.scale_factor} "
              f"threshold={self.threshold}")
        return self

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._state = {"seen": 0, "partial_score": None,
                       "device": None, "dtype": None}

    # ---------- per-layer hook ----------

    def _ensure_torch_buffers(self, device, dtype):
        """Lazily create torch tensors for the probe parameters on the
        right device/dtype, on first hook fire."""
        if (self._state.get("device") == device
                and self._state.get("dtype") == dtype
                and "scaler_mean_t" in self._state):
            return
        self._state["scaler_mean_t"]  = torch.from_numpy(self._scaler_mean_np).to(device, dtype=torch.float32)
        self._state["scaler_scale_t"] = torch.from_numpy(self._scaler_scale_np).to(device, dtype=torch.float32)
        self._state["coef_t"]         = torch.from_numpy(self._coef_np).to(device, dtype=torch.float32)
        self._state["device"] = device
        self._state["dtype"] = dtype

    def _make_hook(self, moe_rank: int, local_targets: list[int], is_last: bool):
        feature_start = moe_rank * self.n_experts
        feature_end   = feature_start + self.n_experts

        def hook(mod, inp, out):
            l_aux, cw, dm, ec = out
            # cw: [tokens, n_experts, capacity]
            tokens = cw.shape[0]
            cw_flat = cw.sum(dim=-1)  # [tokens, n_experts] post-capacity

            # If this is the FIRST MoE layer of a fresh forward pass,
            # initialise the partial score buffer to zeros.
            if moe_rank == 0 or self._state["partial_score"] is None \
                    or self._state["partial_score"].shape[0] != tokens:
                self._ensure_torch_buffers(cw.device, cw.dtype)
                self._state["partial_score"] = torch.zeros(
                    tokens, device=cw.device, dtype=torch.float32
                )
                self._state["seen"] = 0

            # Accumulate this layer's contribution to the linear-probe score.
            # The probe was trained on StandardScaler(combine_weights):
            #   x_scaled = (x - scaler_mean) / scaler_scale
            #   score    = x_scaled @ coef + intercept
            # Per-layer slice:
            cw_layer = cw_flat.float()  # [tokens, n_experts]
            mean_slice  = self._state["scaler_mean_t"][feature_start:feature_end]
            scale_slice = self._state["scaler_scale_t"][feature_start:feature_end]
            coef_slice  = self._state["coef_t"][feature_start:feature_end]
            x_scaled = (cw_layer - mean_slice) / (scale_slice + 1e-8)
            partial = (x_scaled * coef_slice).sum(dim=-1)  # [tokens]
            self._state["partial_score"] = self._state["partial_score"] + partial
            self._state["seen"] += 1

            if not local_targets:
                # No SES target in this layer — no intervention needed
                return out

            if is_last:
                # Add the probe's bias and threshold per-token.
                full_score = self._state["partial_score"] + self._intercept
                # sigmoid threshold: prob > T iff logit > logit(T)
                logit_thr = float(np.log(self.threshold / (1.0 - self.threshold)))
                risk_mask = (full_score > logit_thr)  # [tokens]
                # Apply α only on risky tokens.
                cw_scaled = cw.clone()
                # Build a multiplier tensor [tokens, n_experts, capacity]
                mult = torch.ones_like(cw_scaled)
                for col in local_targets:
                    # tokens × 1 × 1 broadcast
                    token_mask = risk_mask.view(-1, 1, 1)
                    mult[:, col:col+1, :] = torch.where(
                        token_mask,
                        torch.full_like(mult[:, col:col+1, :], self.scale_factor),
                        torch.ones_like(mult[:, col:col+1, :]),
                    )
                cw_scaled = cw * mult
                return (l_aux, cw_scaled, dm, ec)
            else:
                # Earlier MoE layers: blanket α-scale on local targets.
                # (Per-token gating not possible here without seeing future
                # layers; option (a) of the plan.)
                cw_scaled = cw.clone()
                for col in local_targets:
                    cw_scaled[:, col, :] *= self.scale_factor
                return (l_aux, cw_scaled, dm, ec)

        return hook
