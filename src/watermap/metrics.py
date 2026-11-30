"""Binary segmentation metrics for the water class.

Water is the positive class. Accuracy is returned for completeness but not used to compare methods:
with roughly 15 % water, a map that says "no water anywhere" already scores about 85 % accuracy.
"""

from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {truth.shape}")
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        pred, truth = pred[valid], truth[valid]
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """IoU, F1, precision and recall for the water class, plus water fractions and (for reference) accuracy."""
    c = confusion(pred, truth, valid)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    return {
        "iou": _div(tp, tp + fp + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "precision": precision,
        "recall": recall,
        "accuracy": _div(tp + tn, n),
        "ref_water_frac": _div(tp + fn, n),
        "pred_water_frac": _div(tp + fp, n),
        "n_pixels": n,
        **c,
    }
