import numpy as np
import pytest

from watermap.metrics import confusion, scores

TRUTH = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=bool)
PRED = np.array([[1, 0, 1, 0], [1, 0, 0, 0]], dtype=bool)
# TP=2, FP=1, FN=1, TN=4


def test_confusion_counts():
    assert confusion(PRED, TRUTH) == {"tp": 2, "fp": 1, "fn": 1, "tn": 4}


def test_scores_hand_computed():
    s = scores(PRED, TRUTH)
    assert s["iou"] == pytest.approx(2 / 4)
    assert s["f1"] == pytest.approx(4 / 6)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["accuracy"] == pytest.approx(6 / 8)
    assert s["ref_water_frac"] == pytest.approx(3 / 8)


def test_f1_iou_relationship():
    s = scores(PRED, TRUTH)
    assert s["f1"] == pytest.approx(2 * s["iou"] / (1 + s["iou"]))


def test_valid_mask_excludes_pixels():
    valid = np.ones_like(TRUTH)
    valid[0, 2] = False  # drop the false positive
    s = scores(PRED, TRUTH, valid)
    assert s["fp"] == 0 and s["precision"] == 1.0 and s["n_pixels"] == 7


def test_all_land_has_high_accuracy_but_zero_iou():
    truth = np.zeros(100, dtype=bool)
    truth[:10] = True
    s = scores(np.zeros(100, dtype=bool), truth)
    assert s["accuracy"] == pytest.approx(0.9)
    assert s["iou"] == 0 and s["recall"] == 0 and np.isnan(s["precision"])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        scores(np.zeros(3, bool), np.zeros(4, bool))
