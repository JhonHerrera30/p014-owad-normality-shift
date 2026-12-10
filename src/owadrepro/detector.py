"""The anomaly detector: upstream's autoencoder, trained with upstream's own code.

``train`` calls ``AE.train`` unchanged (architecture 497-372-248-124-49 and back,
Adam lr 1e-5, weight decay 1e-6, batch 1024, 10 epochs; threshold = 99th
percentile of the training reconstruction error). ``score`` computes the same
anomaly score as ``AE.test`` (per-sample RMSE between input and reconstruction)
but in batches, so 400,000 rows never go through the network at once.
"""
from __future__ import annotations

import numpy as np
import torch

from .compat import import_upstream


def train(X: np.ndarray, seed: int):
    """Train a fresh autoencoder on ``X``. Returns ``(model, threshold)``."""
    up = import_upstream()
    up.utils.set_random_seed(seed)
    model, thres = up.AE.train(np.ascontiguousarray(X, dtype=np.float32), X.shape[-1])
    return model, float(thres)


@torch.no_grad()
def score(model, X: np.ndarray, idx: np.ndarray | None = None, batch: int = 50_000) -> np.ndarray:
    """Anomaly score = RMSE of the reconstruction, higher means more anomalous."""
    model.eval()
    device = next(model.parameters()).device
    rows = np.arange(len(X)) if idx is None else idx
    out = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), batch):
        sel = rows[start : start + batch]
        x = torch.from_numpy(np.ascontiguousarray(X[sel], dtype=np.float32)).to(device)
        out[start : start + len(sel)] = torch.sqrt(((model(x) - x) ** 2).mean(dim=1)).cpu().numpy()
    return out
