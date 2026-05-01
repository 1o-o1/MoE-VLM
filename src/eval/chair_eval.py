# src/eval/chair_eval.py
"""
CHAIR evaluation: CHAIRs (sentence-level) and CHAIRi (instance-level) metrics.
CHAIRs = fraction of captions with at least one hallucinated object.
CHAIRi = fraction of mentioned objects that are hallucinated.
"""
from src.data.chair_labeler import CHAIRLabeler


class CHAIREvaluator:
    def __init__(self):
        self.labeler = CHAIRLabeler()

    def evaluate(self, records: list[dict]) -> dict:
        """
        records: list of dicts with keys:
            - "caption": str
            - "gt_objects": list[str]
        Returns: {chairs, chairi, n_hallucinated_captions, n_total}
        """
        n_total = len(records)
        n_hal_sentences = 0
        total_chair_i = 0.0

        for rec in records:
            tokens = rec["caption"].split()
            gt_objects = rec["gt_objects"]
            labeled = self.labeler.label_tokens(tokens, gt_objects)
            chair_i = self.labeler.compute_chair_i(tokens, gt_objects)
            total_chair_i += chair_i

            # CHAIRs: caption has at least one hallucinated object
            if any(l == "hallucinated" for l in labeled.values()):
                n_hal_sentences += 1

        chairs = n_hal_sentences / max(1, n_total)
        chairi = total_chair_i / max(1, n_total)

        return {
            "chairs": chairs,
            "chairi": chairi,
            "n_hallucinated_captions": n_hal_sentences,
            "n_total": n_total,
        }
