"""E3 - shift detection: does calibration matter, and is the test well behaved?

Replicates the idea of the paper's Table IV and Fig. 7 on Kyoto, with the
upstream ``ShiftHunter.permu_test`` (1,000 permutations, KL statistic):

  cases (control -> treatment):
    shift          2007 training rows -> random 2011 validation rows (25% anomalies)
    shift_benign   2007 training rows -> random benign 2011 rows
    noshift_2007   2007 training rows -> random benign 2007 rows not used for training
    noshift_paper  a 2011 sample      -> a random subsample of that same sample
                   (the paper's "@T1 with its down-sampling set")
  calibration:     Isotonic (OWAD) or Uncalibrate (raw RMSE)
  K (bins):        3, 5, 10, 20, 30;  treatment size N_t: 1,000 / 10,000 / 50,000
  repeats:         3 random draws of the treatment rows

A correct test gives p < 0.05 on the shift cases and p >= 0.05 on the no-shift
cases. Note found by reading the code: ``permu_test`` builds each histogram with
``np.histogram(x, K)``, i.e. bins spanning that sample's own min-max range, so the
two histograms being compared do not share bin edges. With calibrated outputs
both ranges are close to [0, 1]; with raw RMSE they can differ a lot.

Also saves the scores used for the distribution figure.

Run:  python experiments/e3_shift_detection.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import data, detector, runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

OUT = "e3_shift_detection.jsonl"
SEED = 42
KS = [3, 5, 10, 20, 30]
SIZES = [1_000, 10_000, 50_000]
REPEATS = 3
METHODS = ["Isotonic", "Uncalibrate"]


_calibrators: dict = {}


def calibrator(up, s_con, method: str):
    """Fit once per control set: upstream's set_calibrator is O(n^2) in Python."""
    key = (id(s_con), method)
    if key not in _calibrators:
        cb = up.Calibrator(None, method=method)
        cb.set_calibrator(np.asarray(s_con, dtype=np.float64), is_P_mal=True)
        _calibrators[key] = (cb, s_con)  # keep s_con alive so its id stays unique
    return _calibrators[key][0]


def p_value(up, s_con, s_tre, method: str, k: int) -> float:
    cb = calibrator(up, s_con, method)
    sh = up.ShiftHunter(np.asarray(s_con, dtype=np.float64), np.asarray(s_tre, dtype=np.float64), cb,
                        bin_num=k, ad_type="Tab")
    return float(sh.permu_test(test_bin_num=k))


def main() -> None:
    up = import_upstream()
    d = data.load_kyoto()
    model, thres = detector.train(d.X_train, SEED)
    s_train = detector.score(model, d.X_train)
    split = data.clean_split(d, SEED)
    val_idx = np.setdiff1d(np.arange(len(d.y11)), split.test11_idx)
    s_val11 = detector.score(model, d.X11, val_idx)
    y_val11 = d.y11[val_idx]
    benign07 = np.setdiff1d(np.where(d.y07 == 0)[0], d.train_idx)
    s_benign07 = detector.score(model, d.X07, benign07)

    # scores for the figure (calibration fitted on the training rows)
    cb = up.Calibrator(None, method="Isotonic")
    cb.set_calibrator(np.asarray(s_train, dtype=np.float64), is_P_mal=True)
    np.savez_compressed(
        runlog.path("e3_scores.npz"),
        s_train=s_train, s_val11=s_val11, y_val11=y_val11, s_benign07=s_benign07, thres=thres,
        c_train=cb.process(s_train.astype(np.float64)), c_val11=cb.process(s_val11.astype(np.float64)),
        c_benign07=cb.process(s_benign07.astype(np.float64)),
    )
    del d  # free ~1.6 GB; only scores are needed from here on

    done = runlog.done_keys(OUT, ("case", "method", "k", "n_t", "rep"))
    rng = np.random.default_rng(SEED)
    benign_val11 = s_val11[y_val11 == 0]
    for rep in range(REPEATS):
        paper_control = rng.choice(s_val11, size=50_000, replace=False)
        for n_t in SIZES:
            cases = {
                "shift": (s_train, rng.choice(s_val11, size=n_t, replace=False)),
                "shift_benign": (s_train, rng.choice(benign_val11, size=n_t, replace=False)),
                "noshift_2007": (s_train, rng.choice(s_benign07, size=n_t, replace=False)),
                "noshift_paper": (paper_control, rng.choice(paper_control, size=n_t, replace=False)),
            }
            for case, (con, tre) in cases.items():
                for method in METHODS:
                    for k in KS:
                        if (case, method, k, n_t, rep) in done:
                            continue
                        t0 = time.time()
                        p = p_value(up, con, tre, method, k)
                        row = {"case": case, "method": method, "k": k, "n_t": n_t, "rep": rep, "p_value": p,
                               "seconds": round(time.time() - t0, 1)}
                        runlog.append(OUT, row)
                        print(row, flush=True)


if __name__ == "__main__":
    main()
