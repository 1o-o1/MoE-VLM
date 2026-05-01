# tests/test_pope_parser.py
"""Tests for POPE yes/no parser. Ambiguous or empty replies default to 'no'."""
import pytest

from src.eval.pope import parse_yes_no


@pytest.mark.parametrize("reply, expected", [
    ("Yes.", "yes"),
    ("yes", "yes"),
    ("Yes, there is a dog in the image.", "yes"),
    ("No.", "no"),
    ("no, there is no dog.", "no"),
    ("I cannot determine that from the image.", "no"),
    ("", "no"),
    ("Absolutely yes!", "yes"),
    ("Yeah", "yes"),
    ("Nope", "no"),
])
def test_parse_yes_no(reply, expected):
    assert parse_yes_no(reply) == expected
