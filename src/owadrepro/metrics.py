"""Evaluation metrics.

Two ROC AUCs are reported, on purpose:

* ``auc`` is the standard, exact ROC AUC (scikit-learn ``roc_auc_score``).
* ``notebook_auc`` reproduces what upstream's ``myutils.multi_metrics`` prints:
  it sweeps 1,000 thresholds between 0 and ``thres_max`` (the notebook passes
  1.5 x the detector's threshold) and integrates only that part of the ROC curve.
  Samples scoring above ``thres_max`` are always counted as positives, so the
  curve never reaches FPR = 0 and the value is a truncated approximation. It is
  computed here with sorted arrays instead of 1,000 passes; ``checks/sanity.py``
  verifies it equals upstream's function.
"""
from __future__ import annotations

import numpy as np
from sklearn import metrics


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    return float(metrics.roc_auc_score(y, scores))


def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    return float(metrics.average_precision_score(y, scores))


def notebook_auc(scores: np.ndarray, y: np.ndarray, thres_max: float, split: int = 1000) -> float:
    thresholds = np.linspace(0.0, thres_max, split)
    pos = np.sort(scores[y == 1])
    neg = np.sort(scores[y == 0])
    tp = len(pos) - np.searchsorted(pos, thresholds, side="left")  # score >= threshold
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")
    return float(metrics.auc(fp / len(neg), tp / len(pos)))


def rates_at(scores: np.ndarray, y: np.ndarray, thres: float) -> tuple[float, float]:
    """(TPR, FPR) when flagging ``score > thres``, the detector's own decision rule."""
    pred = scores > thres
    tpr = float(pred[y == 1].mean())
    fpr = float(pred[y == 0].mean())
    return tpr, fpr


def evaluate(scores: np.ndarray, y: np.ndarray, thres: float, prefix: str) -> dict:
    """All metrics for one evaluation set, as a flat dict with a name prefix."""
    if not np.all(np.isfinite(scores)):
        return {f"{prefix}_auc": None, f"{prefix}_ap": None, f"{prefix}_tpr": None, f"{prefix}_fpr": None}
    tpr, fpr = rates_at(scores, y, thres)
    return {
        f"{prefix}_auc": auc(scores, y),
        f"{prefix}_ap": average_precision(scores, y),
        f"{prefix}_tpr": tpr,
        f"{prefix}_fpr": fpr,
    }
