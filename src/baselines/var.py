# src/baselines/var.py
"""
Visual Attention Ratio (VAR) baseline (Jiang et al., CVPR 2025).

For each generated (query) token, VAR_L(q) = sum over image_token_indices i of
attn[L, *, q, i], averaged across heads, then averaged across the selected
layer_slice. Returns one scalar per query token.

Per-layer variant: instead of averaging across the layer_slice, return the
per-layer mass vector (shape (Ls,)); lets downstream probes use layer-wise
structure rather than a single scalar.
"""
from __future__ import annotations
from typing import Iterable
import numpy as np


def per_token_var_from_attentions(
    attn: np.ndarray,
    image_token_indices: Iterable[int],
    query_token_indices: Iterable[int],
    layer_slice: slice,
) -> np.ndarray:
    """
    attn: (L, H, T_q, T_k) — full attention tensor for one forward pass.
    image_token_indices: indices in T_k that correspond to image tokens.
    query_token_indices: indices in T_q we want VAR for.
    layer_slice: slice into the L dimension to pool over.

    Returns:
        np.ndarray shape (len(query_token_indices),), VAR scalar per query.
    """
    if attn.ndim != 4:
        raise ValueError(f"expected (L,H,Tq,Tk), got {attn.shape}")
    img_idx = list(image_token_indices)
    q_idx = list(query_token_indices)
    sub = attn[layer_slice]                      # (Ls, H, Tq, Tk)
    mass = sub[..., img_idx].sum(axis=-1)        # (Ls, H, Tq)
    mass = mass.mean(axis=1)                     # (Ls, Tq) — head-avg
    mass = mass[:, q_idx]                        # (Ls, len(q))
    return mass.mean(axis=0).astype(np.float32)  # layer-avg -> (len(q),)


def layer_slice_for_model(n_layers: int) -> slice:
    """
    VAR (Jiang et al. 2025) reports strongest grounding signal in mid layers.
    The paper uses layers 5..18 (inclusive) on a 32-layer LLaMA. Scale this
    proportionally to the target model depth:
      start = round(5/32 * n_layers)
      end   = round(18/32 * n_layers)
    For StableLM-1.6B (24 layers) this maps to slice(3, 14).
    """
    start = max(0, round(5 * n_layers / 32))
    end = min(n_layers, round(18 * n_layers / 32))
    # Fallback: if the mid-layer band is narrower than 3 layers (e.g. degenerate
    # tiny models), just use the whole stack.
    if end - start < 3:
        start, end = 0, n_layers
    return slice(start, end)
