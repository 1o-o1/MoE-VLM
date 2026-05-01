#!/usr/bin/env python
# scripts/13_label_experts.py
"""
Post-process `expert_profiles.json` locally (no GPU) into per-expert labels.

For each expert we compute:
  - top-K token distribution's POS mix (NOUN/PROPN/VERB/ADJ/ADV/DET/ADP/other)
    using spaCy's `en_core_web_sm`. If spaCy is unavailable, fall back to NLTK
    POS tagger.
  - majority POS + semantic category (rough mapping):
        NOUN/PROPN dominant       -> "object"      (hallucination-prone)
        ADJ dominant              -> "attribute"
        VERB dominant             -> "action"
        DET/ADP/PRON dominant     -> "scaffold"
        mixed                     -> "mixed"
  - overlap with COCO-80 object vocabulary (hallucination-engine indicator).

Writes `results/analysis/expert_labels.json` with one row per expert:
    {"flat_idx", "moe_layer_rank", "expert_idx",
     "functional_label", "pos_distribution", "coco_hit_rate",
     "top_tokens", "one_line_summary"}

The three SES-significant targets (flat_idx 4, 47, 17) get a highlighted
dossier block at the top, which is what ends up in the paper Section 4.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

# COCO 80 vocabulary imported from labeler so it stays a single source of truth.
from src.data.chair_labeler import COCO_OBJECTS, ALIASES


def _load_pos_tagger():
    try:
        import spacy
        try:
            return ("spacy", spacy.load("en_core_web_sm"))
        except Exception:
            pass
    except Exception:
        pass
    # NLTK fallback.
    try:
        import nltk
        # NLTK >= 3.8 renamed the English tagger bundle to *_eng. Try both for
        # forward/backward compatibility; ignore download failures on older
        # versions that don't have the _eng variant.
        resources = [
            ("tokenizers", "punkt"),
            ("tokenizers", "punkt_tab"),
            ("taggers", "averaged_perceptron_tagger"),
            ("taggers", "averaged_perceptron_tagger_eng"),
        ]
        for folder, res in resources:
            try:
                nltk.data.find(f"{folder}/{res}")
            except LookupError:
                try:
                    nltk.download(res, quiet=True)
                except Exception:
                    pass
        return ("nltk", None)
    except Exception as e:
        raise SystemExit(f"Neither spaCy nor NLTK available for POS tagging: {e}")


def _pos_of(word: str, backend: tuple) -> str:
    name, nlp = backend
    if name == "spacy":
        doc = nlp(word)
        if not doc or not doc[0].pos_:
            return "X"
        return doc[0].pos_
    # NLTK fallback, Penn Treebank -> Universal
    import nltk
    tag = nltk.pos_tag([word])[0][1]
    return {
        "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
        "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
        "VBP": "VERB", "VBZ": "VERB",
        "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
        "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
        "DT": "DET", "PDT": "DET", "WDT": "DET",
        "IN": "ADP", "TO": "ADP",
        "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
        "CC": "CCONJ",
    }.get(tag, "X")


def _coco_hit(token: str) -> bool:
    t = token.lower().strip()
    if t in COCO_OBJECTS:
        return True
    if t in ALIASES:
        return True
    return False


def _functional_label(pos_dist: Counter, coco_hit_rate: float) -> str:
    total = sum(pos_dist.values()) or 1
    noun_share = (pos_dist.get("NOUN", 0) + pos_dist.get("PROPN", 0)) / total
    verb_share = pos_dist.get("VERB", 0) / total
    adj_share = pos_dist.get("ADJ", 0) / total
    scaffold_share = sum(pos_dist.get(p, 0) for p in
                         ("DET", "ADP", "PRON", "CCONJ", "PART", "AUX")) / total

    if noun_share >= 0.5 and coco_hit_rate >= 0.25:
        return "object (COCO-heavy)"
    if noun_share >= 0.5:
        return "object"
    if adj_share >= 0.35:
        return "attribute"
    if verb_share >= 0.35:
        return "action"
    if scaffold_share >= 0.4:
        return "scaffold"
    return "mixed"


def _one_line_summary(profile: dict, label: str, pos_dist: Counter,
                       coco_hit_rate: float) -> str:
    top3 = ", ".join(t["token"] for t in profile["top_tokens"][:3])
    pos_top = pos_dist.most_common(2)
    pos_str = ", ".join(f"{p}={n}" for p, n in pos_top)
    return (f"L{profile['moe_layer_rank']}*E{profile['expert_idx']} "
            f"({label}; POS: {pos_str}; COCO-hit={coco_hit_rate:.0%}; "
            f"top: {top3})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--profiles_json", required=True)
    p.add_argument("--stability_json", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--top_k_for_pos", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()

    profiles = json.loads(Path(args.profiles_json).read_text())
    stability = json.loads(Path(args.stability_json).read_text())
    ses_flats = {int(e["flat_idx"]) for e in (stability.get("ses_significant") or [])}

    backend = _load_pos_tagger()

    labeled = []
    for p in profiles["profiles"]:
        top_words = [t["token"] for t in p["top_tokens"][:args.top_k_for_pos]]
        pos_dist: Counter = Counter(_pos_of(w, backend) for w in top_words)
        coco_hit_rate = (sum(1 for w in top_words if _coco_hit(w))
                         / max(1, len(top_words)))
        label = _functional_label(pos_dist, coco_hit_rate)
        row = {
            "flat_idx": p["flat_idx"],
            "moe_layer_rank": p["moe_layer_rank"],
            "expert_idx": p["expert_idx"],
            "functional_label": label,
            "pos_distribution": dict(pos_dist),
            "coco_hit_rate": coco_hit_rate,
            "is_ses_target": p["flat_idx"] in ses_flats,
            "top_tokens": p["top_tokens"][:args.top_k_for_pos],
            "one_line_summary": _one_line_summary(p, label, pos_dist, coco_hit_rate),
        }
        labeled.append(row)

    # Highlight SES targets.
    dossier = [r for r in labeled if r["is_ses_target"]]
    print("=== SES-significant experts dossier ===")
    for r in dossier:
        print(r["one_line_summary"])

    out = {
        "n_experts_labeled": len(labeled),
        "ses_targets": sorted(ses_flats),
        "dossier": dossier,
        "all_experts": labeled,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
