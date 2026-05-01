# src/eval/pope.py
"""
POPE (Li et al., EMNLP 2023) binary-VQA hallucination benchmark support.

Formats:
  Each split file is JSONL (one JSON object per line) or a JSON array with
  fields: question_id, image (relative path), text (question),
  label ("yes" | "no").
  POPE ships three splits: random, popular, adversarial.

We do NOT bundle the POPE data — the loader expects a local path to the
JSONL file, plus an image_root to resolve `image` into an absolute path.

Public API:
  parse_yes_no(text) -> "yes" | "no"     # robust VLM reply parser
  load_pope_split(path) -> list[dict]
  resolve_image_path(entry, image_root) -> str
  score_predictions(entries, predictions) -> dict of metrics
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


# Word-level yes/no cues. We look at the first handful of tokens of the
# reply — if a "yes" cue appears before a "no" cue, the reply is "yes".
_YES_TOKENS = {"yes", "yeah", "yep", "yup", "absolutely", "correct", "right", "true"}
_NO_TOKENS = {"no", "nope", "nah", "cannot", "can't", "not", "don't", "doesn't", "false"}


def parse_yes_no(text: str) -> str:
    """Return 'yes' or 'no'. Ambiguous / empty replies fall to 'no'."""
    s = (text or "").strip().lower()
    if not s:
        return "no"
    tokens = re.findall(r"[a-z']+", s)
    for t in tokens[:8]:
        if t in _YES_TOKENS:
            return "yes"
        if t in _NO_TOKENS:
            return "no"
    return "no"


def load_pope_split(jsonl_path: str) -> list[dict]:
    """Load a POPE split file. Accepts JSONL (one object per line) or a JSON array."""
    p = Path(jsonl_path)
    txt = p.read_text(encoding="utf-8").strip()
    if txt.startswith("["):
        return json.loads(txt)
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def resolve_image_path(entry: dict, image_root: str) -> str:
    return str(Path(image_root) / entry["image"])


def score_predictions(entries: Iterable[dict], predictions: Iterable[str]) -> dict:
    """
    Compute POPE metrics. "yes" is the positive class.

    Args:
        entries: POPE entries with 'label' in {'yes','no'}.
        predictions: parallel list, each in {'yes','no'}.

    Returns dict with n, accuracy, precision, recall, f1, yes_rate, and
    confusion-matrix cells tp/fp/tn/fn.
    """
    entries = list(entries)
    predictions = list(predictions)
    assert len(entries) == len(predictions), f"{len(entries)} != {len(predictions)}"
    tp = fp = tn = fn = 0
    yes_count = 0
    for e, p in zip(entries, predictions):
        gt = e["label"].lower().strip()
        if p == "yes":
            yes_count += 1
            if gt == "yes":
                tp += 1
            else:
                fp += 1
        else:
            if gt == "no":
                tn += 1
            else:
                fn += 1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    yes_rate = yes_count / total if total else 0.0
    return {
        "n": total,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "yes_rate": yes_rate,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
