"""Baselines from the paper's Section V-A3 that need no extra code: retraining.

* Retrain + uncertainty sampling (the paper's "Retrain"): label the treatment
  rows whose score is closest to the detection threshold, drop those that are
  anomalies, retrain from scratch on the old training set plus the new normal rows.
* Retrain + random sampling: same, but the rows to label are drawn at random.
  The upstream notebook's retraining is a special case of this: it takes the
  first rows of 2011, which happen to be all benign.
"""
from __future__ import annotations

import numpy as np

from . import detector


def uncertainty_pick(s_tre: np.ndarray, thres: float, budget: int) -> np.ndarray:
    return np.argsort(np.abs(s_tre - thres), kind="stable")[:budget]


def random_pick(n: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n, size=min(budget, n), replace=False)


def label_and_filter(pick: np.ndarray, y_tre: np.ndarray) -> tuple[np.ndarray, int]:
    """Simulated human labelling: keep the normal rows, count the anomalies found."""
    normal = pick[y_tre[pick] == 0]
    return normal, int(len(pick) - len(normal))


def retrain(X_old: np.ndarray, X_new: np.ndarray, seed: int):
    return detector.train(np.concatenate([X_old, X_new]), seed)
