# tests/test_dataset_builder_alignment.py
"""
Subword / word alignment correctness test for GateDatasetBuilder.
"""
import torch

from src.data.dataset_builder import GateDatasetBuilder


class _StubTokenizer:
    """
    Tiny deterministic tokenizer: words of length > 3 are split in half into
    two subwords. Returns byte offset mapping so the builder can map each
    subword to its parent word span.
    """

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        offsets: list[tuple[int, int]] = []
        input_ids: list[int] = []
        i = 0
        tid = 0
        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            j = i
            while j < len(text) and not text[j].isspace():
                j += 1
            word = text[i:j]
            if len(word) <= 3:
                offsets.append((i, j))
                input_ids.append(tid)
                tid += 1
            else:
                mid = i + len(word) // 2
                offsets.append((i, mid))
                input_ids.append(tid)
                tid += 1
                offsets.append((mid, j))
                input_ids.append(tid)
                tid += 1
            i = j
        if return_offsets_mapping:
            return {"input_ids": input_ids, "offset_mapping": offsets}
        return {"input_ids": input_ids}


def test_subword_inherits_word_label():
    # Caption: "a dog stands near chair" — 5 words. Stub splits any word with
    # len > 3 into two subwords, so we get 8 subwords total:
    #   0: "a"   (0,1)     -> neutral
    #   1: "dog" (2,5)     -> grounded
    #   2: "sta" (6,9)     -> neutral (word "stands")
    #   3: "nds" (9,12)    -> neutral
    #   4: "ne"  (13,15)   -> neutral (word "near")
    #   5: "ar"  (15,17)   -> neutral
    #   6: "ch"  (18,20)   -> hallucinated (word "chair")
    #   7: "air" (20,23)   -> hallucinated
    record = {
        "image_id": 1,
        "caption": "a dog stands near chair",
        "token_labels": {"dog": "grounded", "chair": "hallucinated"},
    }
    n_experts, n_layers = 4, 2
    n_sub = 8
    l0 = torch.stack([torch.full((n_experts,), float(i)) for i in range(n_sub)])
    l1 = torch.stack([torch.full((n_experts,), 10.0 + i) for i in range(n_sub)])
    gates = {
        "layers.0.mlp.deepspeed_moe.gate": l0,
        "layers.1.mlp.deepspeed_moe.gate": l1,
    }

    tok = _StubTokenizer()
    builder = GateDatasetBuilder(n_experts=n_experts, n_layers=n_layers, tokenizer=tok)
    X, y = builder.build_from_gates(record, gates)

    # Retained rows: "dog"(1, grounded), "ch"(6, hallucinated), "air"(7, hallucinated)
    assert y.tolist() == [0, 1, 1]
    assert torch.allclose(X[0], torch.tensor([1.0, 1.0, 1.0, 1.0, 11.0, 11.0, 11.0, 11.0]))
    assert torch.allclose(X[1], torch.tensor([6.0, 6.0, 6.0, 6.0, 16.0, 16.0, 16.0, 16.0]))
    assert torch.allclose(X[2], torch.tensor([7.0, 7.0, 7.0, 7.0, 17.0, 17.0, 17.0, 17.0]))


def test_empty_label_map_yields_empty_dataset():
    record = {
        "image_id": 2,
        "caption": "hello world",
        "token_labels": {},
    }
    gates = {"layers.0.mlp.deepspeed_moe.gate": torch.zeros(3, 4)}

    tok = _StubTokenizer()
    builder = GateDatasetBuilder(n_experts=4, n_layers=1, tokenizer=tok)
    X, y = builder.build_from_gates(record, gates)
    assert X.shape == (0, 4)
    assert y.shape == (0,)


def test_punctuation_stripping():
    # Period attached to hallucinated word must not prevent the label lookup.
    record = {
        "image_id": 3,
        "caption": "cat.",  # stub produces 1 subword "cat." span (0,4)
        "token_labels": {"cat": "hallucinated"},
    }
    gates = {"layers.0.mlp.deepspeed_moe.gate": torch.tensor([[1.0, 1.0, 1.0, 1.0]])}

    tok = _StubTokenizer()
    builder = GateDatasetBuilder(n_experts=4, n_layers=1, tokenizer=tok)
    X, y = builder.build_from_gates(record, gates)
    assert y.tolist() == [1]
