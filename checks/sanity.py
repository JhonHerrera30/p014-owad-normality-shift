"""Quick checks that our helpers match upstream before trusting any result.

1. ``metrics.notebook_auc`` equals upstream ``myutils.multi_fpr_tpr`` + ``metrics.auc``.
2. ``detector.score`` (batched) equals upstream ``AE.test`` scores.
3. ``data.clean_split`` is stratified and its sets are disjoint.

Run:  python checks/sanity.py   (about a minute; trains one small autoencoder)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import data, detector, metrics  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402


def main() -> None:
    up = import_upstream()
    rng = np.random.default_rng(0)

    # 1. notebook AUC
    y = rng.integers(0, 2, 20_000)
    s = rng.normal(0.1 + 0.05 * y, 0.03).astype(np.float32)
    fprs, tprs = up.utils.multi_fpr_tpr(s, y, 0.15)
    ref = skm.auc(fprs, tprs)
    ours = metrics.notebook_auc(s, y, 0.15)
    assert abs(ref - ours) < 1e-9, (ref, ours)
    print(f"1. notebook_auc matches upstream: {ours:.6f}")

    # 2. batched scores
    d = data.load_kyoto()
    small = d.X_train[:5_000]
    model, thres = detector.train(small, 0)
    _, ref_scores = up.AE.test(model, thres, small[:2_000])
    ours_scores = detector.score(model, small[:2_000], batch=300)
    assert np.allclose(ref_scores, ours_scores, rtol=1e-5, atol=1e-6), np.abs(ref_scores - ours_scores).max()
    print(f"2. batched scores match AE.test (max diff {np.abs(ref_scores - ours_scores).max():.2e})")

    # 3. split
    sp = data.clean_split(d, 0)
    assert len(np.intersect1d(sp.treatment_idx, sp.test11_idx)) == 0
    assert len(np.intersect1d(sp.hold07_idx, d.train_idx)) == 0
    share_test = d.y11[sp.test11_idx].mean()
    share_tre = d.y11[sp.treatment_idx].mean()
    assert abs(share_test - d.y11.mean()) < 1e-3 and abs(share_tre - d.y11.mean()) < 0.01
    print(f"3. split ok: test {len(sp.test11_idx)} rows ({share_test:.3%} anomalies), "
          f"treatment {len(sp.treatment_idx)} ({share_tre:.3%}), 2007 holdout {len(sp.hold07_idx)}")
    print("all checks passed")


if __name__ == "__main__":
    main()
