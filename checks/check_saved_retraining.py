"""Where the Kyoto notebook's saved retraining result (ROC AUC 0.790) comes from.

The notebook's retraining cell has the same code and the same saved output, character
for character, in the notebook's first commit (971ae67, 12 Jan 2023), where the label
budget ``ohd_bgt`` was 10,000. On 16 Jan 2023 (dc1ffb1) the authors raised the budget
to 20,000 and re-ran the cells up to OWAD, but not the retraining cell, so its saved
output is still the one from the 10,000-row run.

This script re-runs that cell (cell 12) with a chosen number of new 2011 rows, with
upstream's own functions and from upstream's demo folder, as the notebook does, and
prints what the notebook prints. Cells 3 and 4 are replayed for the scaler and the
data; the initial detector's training is skipped because cell 12 re-seeds every
generator (``utils.set_random_seed()``) before it builds and trains a new detector, so
nothing else from the earlier cells reaches it.

With upstream's pinned libraries (torch 1.7.1, environment in docs/METHODS.md,
section 7.1), 10,000 rows reproduce the saved output and 20,000 rows, what the
notebook's code does today, give 0.845. The logs are in results/notebook_check/. With
this repository's torch 1.13.1 the random draws differ (the initial training's
first-epoch loss is 0.5% off the saved one), so the numbers do not match the notebook's
to the digit; E1b runs the 10,000-row case over 21 seeds in that environment.

Run (from the repository root):  <python> checks/check_saved_retraining.py 10000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OWAD_DIR = Path(os.environ.get("OWAD_DIR", ROOT / "third_party" / "OWAD")).resolve()


def main(n_new: int) -> None:
    import yaml

    if int(yaml.__version__.split(".")[0]) >= 6:  # upstream's loader-less yaml.load fails there (see compat.py)
        sys.path.insert(0, str(ROOT / "src"))
        from owadrepro.compat import _install_yaml_shim

        _install_yaml_shim()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(OWAD_DIR / "demo")  # the notebook's working directory: it loads ./data/*.npz
    sys.path += [str(OWAD_DIR / "admodels"), str(OWAD_DIR / "moudles"), str(OWAD_DIR)]
    import AE  # noqa: E402  (upstream module names)
    import myutils as utils
    import torch
    from sklearn.preprocessing import MinMaxScaler

    print(f"torch {torch.__version__}, numpy {np.__version__}, new 2011 rows: {n_new}", flush=True)

    # cell 3, without the training call
    feat = np.load("./data/2007.npz")
    train_num = 50000
    X, y = feat["X"], feat["y"]
    scaler = MinMaxScaler().fit(X[y == 0][:train_num])

    # cell 4, the data only
    X_0 = scaler.transform(np.load("./data/2007.npz")["X"])
    feat_1 = np.load("./data/2011.npz")
    X_1, y_1 = scaler.transform(feat_1["X"]), feat_1["y"]

    # cell 12, with ohd_bgt = n_new
    utils.set_random_seed()
    X_retrain = np.concatenate((X_0[:train_num], X_1[:n_new]))
    retrain_model, retrain_thres = AE.train(X_retrain, X_retrain.shape[-1])
    print("After Retraining:")
    _, y_prob = AE.test(retrain_model, retrain_thres, X_1)
    utils.multi_metrics(y_prob, y_1, retrain_thres * 1.5)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000)
