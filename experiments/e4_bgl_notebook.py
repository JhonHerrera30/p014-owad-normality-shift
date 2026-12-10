"""E4 - the upstream BGL notebook (log anomaly detection, DeepLog), three seeds,
with one addition: a held-out evaluation.

The notebook (demo/LogAD_LSTM_BGL.ipynb) claims that OWAD lifts the F1-score on
the treatment logs from 0.44 to 0.78 with 30,000 labels, while retraining stays
at 0.44. Its protocol, re-run here exactly:
  train     = first 100,000 normal sequences of the control file
  control   = first 100,000 rows of the control file
  treatment = first 100,000 rows of the treatment file (OWAD's validation set)
  OWAD with 30,000 labels; Retrain = training rows + first 30,000 treatment rows
  evaluation on the whole treatment file (200,000 rows)

Data facts (checked 3 Dec 2026): the treatment file holds 980 anomalies; 969 sit
in rows 100,000-199,999 and 11 in the first 30,000 rows (so the first 100,000,
used for adaptation, hold 11, all of them inside the 30,000 used by retraining).
The notebook's evaluation set therefore mixes rows the model adapted on (almost
all normal) with rows it never saw (almost all the anomalies).

Added here: the same metrics on the held-out half only (treatment rows
100,000-199,999), and on the 96,113 control rows not used for training
(rows 103,887 onward, 48 anomalies) to measure forgetting.

Run:  python experiments/e4_bgl_notebook.py   (about 20 minutes per seed on CPU)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import runlog  # noqa: E402
from owadrepro.compat import OWAD_DIR, import_upstream  # noqa: E402

OUT = "e4_bgl_notebook.jsonl"
SEEDS = [42, 0, 1]
TRAIN_NUM = 100_000
VALI_NUM = 100_000
BUDGET = 30_000


def load(name: str):
    with np.load(OWAD_DIR / "demo" / "data" / f"{name}.npz", allow_pickle=False) as d:
        return d["input"], d["output"], d["label"]


def main() -> None:
    up = import_upstream()
    import DeepLog  # noqa: E402  (upstream module, importable after import_upstream)

    X_ic, X_oc, y_c = load("logad_con")
    X_it, X_ot, y_t = load("logad_tre")
    train_rows = np.where(y_c == 0)[0][:TRAIN_NUM]
    con_hold = np.arange(max(VALI_NUM, train_rows.max() + 1), len(y_c))  # control rows never used
    tre_hold = np.arange(VALI_NUM, len(y_t))  # treatment rows never used for adaptation
    con = {"input": X_ic, "output": X_oc}
    tre = {"input": X_it, "output": X_ot}
    done = runlog.done_keys(OUT, ("seed", "method"))

    for seed in SEEDS:
        if (seed, "retrain_notebook") in done:
            print(f"seed {seed}: already done")
            continue
        t0 = time.time()

        def evaluate(model) -> dict:
            pred_t, _ = DeepLog.test(model, tre)
            pred_c, _ = DeepLog.test(model, con)
            pred_t, pred_c = np.asarray(pred_t), np.asarray(pred_c)
            out = {}
            for name, y, p in (("tre_all", y_t, pred_t), ("tre_hold", y_t[tre_hold], pred_t[tre_hold]),
                               ("con_hold", y_c[con_hold], pred_c[con_hold])):
                out[f"{name}_f1"] = float(skm.f1_score(y, p))
                out[f"{name}_precision"] = float(skm.precision_score(y, p, zero_division=0))
                out[f"{name}_recall"] = float(skm.recall_score(y, p))
                out[f"{name}_fp"] = int(((p == 1) & (y == 0)).sum())
            out["tre_adapt_rows_fp"] = int(((pred_t[:VALI_NUM] == 1) & (y_t[:VALI_NUM] == 0)).sum())
            return out

        def record(method: str, model, **extra):
            row = {"seed": seed, "method": method, **evaluate(model), "seconds": round(time.time() - t0, 1), **extra}
            runlog.append(OUT, row)
            print(seed, method, {k: round(row[k], 3) for k in ("tre_all_f1", "tre_hold_f1", "con_hold_f1")},
                  flush=True)

        # base model, exactly as the notebook
        up.utils.set_random_seed(seed)
        model = DeepLog.train({"input": X_ic[train_rows], "output": X_oc[train_rows]})
        _, prob_con = DeepLog.test(model, con)
        _, prob_tre = DeepLog.test(model, tre)
        record("no_update", model)

        # OWAD, exactly as the notebook
        X_con = {"input": X_ic[:VALI_NUM], "output": X_oc[:VALI_NUM]}
        X_tre = {"input": X_it[:VALI_NUM], "output": X_ot[:VALI_NUM]}
        up.utils.set_random_seed(seed)
        cb = up.Calibrator(X_con, method="Isotonic")
        cb.set_calibrator(np.asarray(prob_con[:VALI_NUM], dtype=np.float64), is_P_mal=False)
        sh = up.ShiftHunter(np.asarray(prob_con[:VALI_NUM], dtype=np.float64),
                            np.asarray(prob_tre[:VALI_NUM], dtype=np.float64), cb, ad_type="Seq")
        p_value = float(sh.permu_test())
        up.utils.set_random_seed(seed)
        sh.explainer(X_tre, y_t[:VALI_NUM], label_num=BUDGET, verbose=False)
        sh.adapter(model, verbose=False)
        record("owad_official", sh.model, p_value=p_value)

        # Retrain, exactly as the notebook (the 30,000 treatment rows are not filtered;
        # they contain 11 anomalies)
        up.utils.set_random_seed(seed)
        model_re = DeepLog.train({
            "input": np.concatenate((X_ic[train_rows], X_it[:BUDGET])),
            "output": np.concatenate((X_oc[train_rows], X_ot[:BUDGET])),
        })
        record("retrain_notebook", model_re)
        print(f"seed {seed} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
