"""E3b - is the shift test's error rate caused by per-sample histogram bins?

E3 found two kinds of wrong verdicts: with raw RMSE the test sometimes missed a
real shift (mostly with K = 20 or 30 bins), and with calibrated outputs and only
1,000 treatment rows it sometimes flagged a shift between two sets of benign
2007 rows. Upstream's statistic builds each histogram with np.histogram(x, K):
bins spanning that sample's own min-max, so the two compared histograms do not
share bin edges.

Here every test is run twice on the SAME random draw: once with upstream's
statistic and once with the identical statistic computed on shared bin edges
(0..1 for calibrated outputs; the pooled min..max for raw RMSE). Same KL
divergence with +1 smoothing, same mlxtend permutation test, 1,000 rounds, seed 42.
If the errors vanish with shared edges, the bins are the cause.

Uses the scores saved by e3_shift_detection.py (results/e3_scores.npz).
Run:  python experiments/e3b_fixed_bins.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mlxtend.evaluate import permutation_test
from scipy.stats import entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

OUT = "e3b_fixed_bins.jsonl"
KS = [5, 30]
SIZES = [1_000, 10_000]
REPEATS = 10
ROUNDS = 1_000


def kl_stat(edges=None, k=None):
    """Upstream's statistic (edges=None: per-sample bins) or the shared-edge version."""
    def stat(x, y):  # x = treatment (observed), y = control (expected), as upstream
        if edges is None:
            fx, fy = np.histogram(x, k)[0], np.histogram(y, k)[0]
        else:
            fx, fy = np.histogram(x, edges)[0], np.histogram(y, edges)[0]
        expected = fx.sum() * fy / fy.sum() + 1
        return entropy(fx + 1, expected)
    return stat


def calibrate(up, control_raw):
    cb = up.Calibrator(None, method="Isotonic")
    cb.set_calibrator(np.asarray(control_raw, dtype=np.float64), is_P_mal=True)
    return cb


def main() -> None:
    up = import_upstream()
    z = np.load(runlog.path("e3_scores.npz"))
    s_train, s_val11, y_val11, s_benign07 = z["s_train"], z["s_val11"], z["y_val11"], z["s_benign07"]
    cb_train = calibrate(up, s_train)
    done = runlog.done_keys(OUT, ("case", "method", "k", "n_t", "rep"))
    rng = np.random.default_rng(7)
    benign_val11 = s_val11[y_val11 == 0]

    for rep in range(REPEATS):
        paper_control = rng.choice(s_val11, size=50_000, replace=False)
        cb_paper = calibrate(up, paper_control)
        for n_t in SIZES:
            draws = {
                "shift": (s_train, rng.choice(s_val11, size=n_t, replace=False), cb_train),
                "shift_benign": (s_train, rng.choice(benign_val11, size=n_t, replace=False), cb_train),
                "noshift_2007": (s_train, rng.choice(s_benign07, size=n_t, replace=False), cb_train),
                "noshift_paper": (paper_control, rng.choice(paper_control, size=n_t, replace=False), cb_paper),
            }
            for case, (con, tre, cb) in draws.items():
                for method in ("Isotonic", "Uncalibrate"):
                    if method == "Isotonic":
                        c, t = cb.process(con.astype(np.float64)), cb.process(tre.astype(np.float64))
                    else:
                        c, t = con.astype(np.float64), tre.astype(np.float64)
                    for k in KS:
                        if (case, method, k, n_t, rep) in done:
                            continue
                        if method == "Isotonic":
                            edges = np.linspace(0.0, 1.0, k + 1)
                        else:
                            pooled = np.concatenate([c, t])
                            edges = np.linspace(pooled.min(), pooled.max(), k + 1)
                        row = {"case": case, "method": method, "k": k, "n_t": n_t, "rep": rep}
                        for name, func in (("p_upstream", kl_stat(k=k)), ("p_shared_edges", kl_stat(edges=edges))):
                            row[name] = float(permutation_test(t, c, method="approximate", num_rounds=ROUNDS,
                                                               func=func, seed=42))
                        runlog.append(OUT, row)
                        print(row, flush=True)


if __name__ == "__main__":
    main()
