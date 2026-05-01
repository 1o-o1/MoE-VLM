# src/eval/bertscore_proxy.py
"""
Fluency proxy for Phase 3: how much does intervention degrade captions on
baseline-GROUNDED images? We score each intervention caption vs the baseline
caption using BERTScore-F1 (roberta-large). If the model isn't available
we fall back to ROUGE-L F1.

This lets us answer: "at alpha = 0.3, do we cut CHAIRi without destroying the
caption?" — a high fluency F1 means the intervention is a surgical edit, not
a complete rewrite.
"""
from __future__ import annotations
from typing import Iterable


def _try_bertscore(cands: list[str], refs: list[str]) -> list[float] | None:
    try:
        from bert_score import score  # type: ignore
        _, _, F1 = score(
            cands, refs,
            model_type="roberta-large",
            lang="en",
            rescale_with_baseline=False,
            verbose=False,
        )
        return [float(x) for x in F1]
    except Exception as e:
        print(f"[fluency] BERTScore unavailable ({e}); falling back to ROUGE-L")
        return None


def _rouge_l_f1(cand: str, ref: str) -> float:
    """LCS-based ROUGE-L F1 on whitespace tokens."""
    a = cand.split()
    b = ref.split()
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if a[i] == b[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 2 * p * r / (p + r)


def fluency_f1(cands: Iterable[str], refs: Iterable[str]) -> list[float]:
    """Per-pair fluency score in [0, 1]. Uses BERTScore when available, else ROUGE-L."""
    cands = list(cands)
    refs = list(refs)
    assert len(cands) == len(refs), f"{len(cands)} != {len(refs)}"
    if not cands:
        return []
    scores = _try_bertscore(cands, refs)
    if scores is not None:
        return scores
    return [_rouge_l_f1(c, r) for c, r in zip(cands, refs)]
