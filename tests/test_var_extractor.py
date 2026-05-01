# tests/test_var_extractor.py
"""Tests for VAR (Visual Attention Ratio) extractor."""
import numpy as np

from src.baselines.var import per_token_var_from_attentions, layer_slice_for_model


def test_var_sums_image_mass():
    # 2 layers, 1 head, 5 tokens: [img_0, img_1, txt_2, txt_3, txt_4]
    L, H, T = 2, 1, 5
    attn = np.zeros((L, H, T, T), dtype=np.float32)
    # query 2 puts 0.3 mass on img_0, 0.2 on img_1, rest spread on text
    attn[:, 0, 2, :] = [0.3, 0.2, 0.2, 0.2, 0.1]
    attn[:, 0, 3, :] = [0.1, 0.1, 0.3, 0.3, 0.2]
    attn[:, 0, 4, :] = [0.0, 0.0, 0.0, 1.0, 0.0]

    vars_per_token = per_token_var_from_attentions(
        attn, image_token_indices=[0, 1],
        query_token_indices=[2, 3, 4], layer_slice=slice(0, 2),
    )
    assert vars_per_token.shape == (3,)
    assert np.isclose(vars_per_token[0], 0.5)   # 0.3 + 0.2
    assert np.isclose(vars_per_token[1], 0.2)   # 0.1 + 0.1
    assert np.isclose(vars_per_token[2], 0.0)


def test_var_multi_head_averaged():
    # 1 layer, 2 heads, ensure head-averaging works.
    L, H, T = 1, 2, 4
    attn = np.zeros((L, H, T, T), dtype=np.float32)
    # query 2: head 0 puts 0.6 on img_0, head 1 puts 0.2 -> avg 0.4
    attn[0, 0, 2, :] = [0.6, 0.0, 0.4, 0.0]
    attn[0, 1, 2, :] = [0.2, 0.0, 0.8, 0.0]

    out = per_token_var_from_attentions(
        attn, image_token_indices=[0], query_token_indices=[2],
        layer_slice=slice(0, 1),
    )
    assert np.isclose(out[0], 0.4)


def test_layer_slice_for_24_layer_model():
    s = layer_slice_for_model(24)
    assert s.start == 4 or s.start == 3  # round(5*24/32)=3.75 -> 4 or 3 (banker's)
    assert s.stop == 14                  # round(18*24/32) = 13.5 -> 14


def test_layer_slice_for_32_layer_matches_paper():
    s = layer_slice_for_model(32)
    assert s.start == 5
    assert s.stop == 18


def test_layer_slice_fallback_for_tiny_model():
    s = layer_slice_for_model(3)  # degenerate; fallback to full
    assert s.start == 0 and s.stop == 3
