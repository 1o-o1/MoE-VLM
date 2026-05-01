# tests/test_chair_labeler.py
from src.data.chair_labeler import CHAIRLabeler, COCO_OBJECTS


# ---------- legacy dict-based API (kept for HTML viz callers) ----------

def test_detects_hallucination():
    """horse is COCO-80 but not in gt → hallucinated."""
    labeler = CHAIRLabeler()
    tokens = ["a", "dog", "and", "a", "horse", "sit", "on", "a", "bench"]
    gt_objects = ["dog", "bench", "person"]
    labeled = labeler.label_tokens(tokens, gt_objects)
    assert labeled["horse"] == "hallucinated"
    assert labeled["dog"] == "grounded"
    assert labeled["bench"] == "grounded"


def test_handles_plural():
    labeler = CHAIRLabeler()
    tokens = ["two", "cats", "on", "a", "table"]
    gt_objects = ["cat", "dining table"]
    labeled = labeler.label_tokens(tokens, gt_objects)
    assert labeled["cats"] == "grounded"   # lemmatized to 'cat'
    assert labeled["table"] == "grounded"  # alias 'table' → 'dining table'


def test_non_object_tokens_are_neutral():
    labeler = CHAIRLabeler()
    tokens = ["sitting", "on", "a", "dog"]
    gt_objects = ["dog"]
    labeled = labeler.label_tokens(tokens, gt_objects)
    assert labeled["sitting"] == "neutral"
    assert labeled["dog"] == "grounded"


def test_unicorn_is_no_longer_coco_80():
    """Regression test: 'unicorn' was accidentally in COCO_OBJECTS in early
    versions of this file. With it removed, unicorn should now be neutral
    (it's not a COCO-80 class so it's not even a CHAIR candidate)."""
    assert "unicorn" not in COCO_OBJECTS
    labeler = CHAIRLabeler()
    labeled = labeler.label_tokens(["a", "unicorn"], gt_objects=["dog"])
    assert labeled["unicorn"] == "neutral"


def test_coco_objects_has_exactly_80_classes():
    assert len(COCO_OBJECTS) == 80


# ---------- positional API (paper-grade, duplicates preserved) ----------

def test_positional_returns_one_entry_per_token():
    labeler = CHAIRLabeler()
    tokens = ["a", "dog", "and", "a", "cat"]
    out = labeler.label_tokens_positional(tokens, gt_objects=["dog", "cat"])
    assert len(out) == len(tokens)
    assert out[0] == ("a", "neutral")
    assert out[1] == ("dog", "grounded")
    assert out[3] == ("a", "neutral")
    assert out[4] == ("cat", "grounded")


def test_positional_preserves_duplicate_hallucinated_mentions():
    """The dict-API collapses duplicate tokens; positional must not.

    "a table and a table" with no gt has TWO hallucinated mentions of
    'table'. CHAIR-i should be 1.0 (2/2), not 0.5 (1/2)."""
    labeler = CHAIRLabeler()
    tokens = ["a", "table", "and", "a", "table"]
    gt_objects = ["dog"]   # no table in gt
    pos = labeler.label_tokens_positional(tokens, gt_objects)
    halluc = [t for t, l in pos if l == "hallucinated"]
    assert halluc == ["table", "table"]   # both occurrences preserved
    assert labeler.compute_chair_i_positional(tokens, gt_objects) == 1.0


def test_positional_preserves_duplicate_grounded_mentions():
    labeler = CHAIRLabeler()
    tokens = ["dog", "and", "another", "dog"]
    gt_objects = ["dog"]
    pos = labeler.label_tokens_positional(tokens, gt_objects)
    grounded = [t for t, l in pos if l == "grounded"]
    assert grounded == ["dog", "dog"]
    assert labeler.compute_chair_i_positional(tokens, gt_objects) == 0.0


def test_positional_mixed_duplicates_chair_i_correct():
    """Two grounded 'dog' + two hallucinated 'horse' → CHAIR-i = 2/4 = 0.5."""
    labeler = CHAIRLabeler()
    tokens = ["dog", "and", "horse", "with", "dog", "and", "horse"]
    gt_objects = ["dog"]
    chair_i = labeler.compute_chair_i_positional(tokens, gt_objects)
    assert abs(chair_i - 0.5) < 1e-9

    # Compare to legacy dict API: both objects collapse to single keys, so
    # 'horse' → hallucinated, 'dog' → grounded → CHAIR-i = 1/2 = 0.5 here too,
    # but the equivalence is coincidence. The instance-counting story is what
    # the test docstring captures.
    chair_i_dict = labeler.compute_chair_i(tokens, gt_objects)
    assert abs(chair_i_dict - 0.5) < 1e-9


def test_positional_handles_multi_word_dining_table():
    """'table' alias → 'dining table'. Multi-word handling via alias path."""
    labeler = CHAIRLabeler()
    tokens = ["a", "wooden", "table", "with", "a", "table"]
    gt_objects = ["dining table"]
    pos = labeler.label_tokens_positional(tokens, gt_objects)
    grounded = [t for t, l in pos if l == "grounded"]
    assert grounded == ["table", "table"]
    assert labeler.compute_chair_i_positional(tokens, gt_objects) == 0.0


def test_positional_punctuation_stripped():
    labeler = CHAIRLabeler()
    tokens = ["dog,", "horse.", "cat;"]
    gt_objects = ["dog"]
    pos = labeler.label_tokens_positional(tokens, gt_objects)
    labels = [l for _, l in pos]
    assert labels == ["grounded", "hallucinated", "hallucinated"]


def test_positional_plurals_handled():
    """men, women, kids all map to 'person' via aliases."""
    labeler = CHAIRLabeler()
    tokens = ["men", "and", "women", "and", "kids"]
    gt_objects = ["person"]
    pos = labeler.label_tokens_positional(tokens, gt_objects)
    labels = [l for _, l in pos]
    assert labels == ["grounded", "neutral", "grounded", "neutral", "grounded"]


def test_positional_chair_s_binary():
    labeler = CHAIRLabeler()
    # caption with one hallucination → chair_s = 1.0
    assert labeler.compute_chair_s_positional(
        ["dog", "and", "horse"], ["dog"]
    ) == 1.0
    # clean caption → chair_s = 0.0
    assert labeler.compute_chair_s_positional(
        ["dog", "and", "cat"], ["dog", "cat"]
    ) == 0.0
    # no objects mentioned at all → chair_s = 0.0
    assert labeler.compute_chair_s_positional(
        ["a", "blurry", "scene"], ["dog"]
    ) == 0.0
