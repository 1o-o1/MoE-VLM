# src/eval/pope_eval.py
"""
POPE evaluation: yes/no object presence questions.
Metrics: accuracy, precision, recall, F1.
"""
import json
from pathlib import Path


class POPEEvaluator:
    def __init__(self, pope_json_path: str):
        with open(pope_json_path) as f:
            self.questions = json.load(f)

    def evaluate(self, predictions: list[str]) -> dict:
        """
        predictions: list of "yes"/"no" strings, aligned with self.questions.
        Returns: {accuracy, precision, recall, f1}
        """
        assert len(predictions) == len(self.questions)
        tp = fp = tn = fn = 0
        for pred, q in zip(predictions, self.questions):
            gt = q["label"].lower().strip()
            pred = pred.lower().strip()
            if pred == "yes" and gt == "yes":
                tp += 1
            elif pred == "yes" and gt == "no":
                fp += 1
            elif pred == "no" and gt == "no":
                tn += 1
            else:
                fn += 1
        accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        }
