"""Kyoto 2006+ features shipped with OWAD, and the two evaluation protocols.

Facts about the shipped files (checked 3 Dec 2026): ``2007.npz`` and ``2011.npz``
each hold 400,000 rows x 497 features (values 0 to 100). In both files the
anomalies are one contiguous block at the end: rows 300,000-399,999 in 2007
(100,000 anomalies) and rows 299,999-399,999 in 2011 (100,001 anomalies). The
first 300,000 (299,999) rows are benign.

That ordering matters for the upstream notebook: its "control" and "treatment"
sets are the first 100,000 rows, so they contain no anomaly at all, and its
evaluation set is the whole 2011 file, which includes the treatment rows used
for adaptation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from .compat import OWAD_DIR

DATA_DIR = OWAD_DIR / "demo" / "data"
TRAIN_NUM = 50_000  # as in the notebook and the paper ("50K normal samples for training KitNET")


def load_year(year: int) -> tuple[np.ndarray, np.ndarray]:
    """Load one year as float32 features and int8 labels (1 = anomaly)."""
    with np.load(DATA_DIR / f"{year}.npz", allow_pickle=False) as d:
        X = d["X"].astype(np.float32)  # float64 on disk: 1.6 GB per year, halve it
        y = d["y"].astype(np.int8)
    return X, y


@dataclass
class Kyoto:
    X07: np.ndarray
    y07: np.ndarray
    X11: np.ndarray
    y11: np.ndarray
    train_idx: np.ndarray  # rows of 2007 used to train the detector

    @property
    def X_train(self) -> np.ndarray:
        return self.X07[self.train_idx]


def load_kyoto() -> Kyoto:
    """Both years, min-max scaled with statistics of the training rows only.

    The training rows are the first 50,000 benign rows of 2007, exactly as in
    the upstream notebook. Scaling is done in place to keep memory low.
    """
    X07, y07 = load_year(2007)
    X11, y11 = load_year(2011)
    train_idx = np.where(y07 == 0)[0][:TRAIN_NUM]
    scaler = MinMaxScaler(copy=False).fit(X07[train_idx])
    X07 = scaler.transform(X07)
    X11 = scaler.transform(X11)
    return Kyoto(X07=X07, y07=y07, X11=X11, y11=y11, train_idx=train_idx)


@dataclass
class CleanSplit:
    """Paper-style protocol (Section V-A2): the 2011 data is split 1:1 into a
    validation half (where the treatment set is drawn and adaptation happens)
    and a test half (used only for evaluation)."""

    treatment_idx: np.ndarray  # rows of 2011, drawn from the validation half
    test11_idx: np.ndarray  # rows of 2011 never seen during adaptation
    hold07_idx: np.ndarray  # rows of 2007 not used for training (forgetting check)


def clean_split(data: Kyoto, seed: int, n_treatment: int = TRAIN_NUM) -> CleanSplit:
    """Stratified 50/50 split of 2011, then ``n_treatment`` random validation rows.

    ``n_treatment`` defaults to the training-set size: the paper sets the
    control:treatment ratio to 1:1. The treatment set keeps its natural ~25%
    anomaly share, as in the paper (anomalies are filtered by "human" labelling).
    """
    rng = np.random.default_rng(seed)
    val, test = [], []
    for cls in (0, 1):
        idx = np.where(data.y11 == cls)[0]
        rng.shuffle(idx)
        half = len(idx) // 2
        val.append(idx[:half])
        test.append(idx[half:])
    val_idx = np.concatenate(val)
    test11_idx = np.sort(np.concatenate(test))
    treatment_idx = np.sort(rng.choice(val_idx, size=n_treatment, replace=False))
    hold07_idx = np.setdiff1d(np.arange(len(data.y07)), data.train_idx)
    return CleanSplit(treatment_idx=treatment_idx, test11_idx=test11_idx, hold07_idx=hold07_idx)
