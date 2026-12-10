"""E1 - does retraining's advantage over OWAD hold across seeds?

The upstream Kyoto notebook (demo/NIDS_KitNET_Kyoto.ipynb), re-run with its own
protocol for 21 seeds: 42 (the notebook's default) and 0-19.

  train      = first 50,000 benign rows of 2007
  control    = first 100,000 rows of 2007, treatment = first 100,000 rows of 2011
               (both all benign, see data.py)
  OWAD       = upstream pipeline as released, 20,000-label budget
  Retrain    = a fresh detector on 2007[:50,000] + 2011[:20,000] (the notebook's baseline)

Run unmodified on our machine with its default seed, the notebook gives retraining
0.844 and OWAD 0.815 (its saved output: 0.790 and 0.813; the 0.790 is left over from
an earlier run with 10,000 new rows, see E1b and docs/METHODS.md section 7).
The question, as set by the staff contact (8 Dec 2026): does that advantage hold
across several seeds?

Each method is scored on three sets:

* ``y2011``     the whole 2011 file, as the notebook does. It contains the
                100,000 treatment rows both methods adapted or retrained on.
* ``hold2011``  2011 rows 100,000-399,999: never seen by either method
                (199,999 benign rows and all 100,001 anomalies).
* ``hold2007``  2007 rows 100,000-399,999: never seen by either method
                (forgetting check).

Seed 42 matches our unmodified run of the notebook to within 0.0002 AUC. The
detector of each seed is the same for all three methods ("No update" is that
detector, unadapted).

Run:  python experiments/e1_notebook_protocol.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import data, detector, metrics, owad, runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

SEEDS = [42] + list(range(20))
VALI_NUM = 100_000  # control and treatment size, as in the notebook
BUDGET = 20_000  # OWAD's labels, and the number of 2011 rows retraining gets
OUT = "e1_notebook_protocol.jsonl"


def main(budget: int = BUDGET, out: str = OUT) -> None:
    """Run the protocol for every seed; ``budget`` is both OWAD's labels and retraining's new rows."""
    import_upstream()
    d = data.load_kyoto()
    hold11 = np.arange(VALI_NUM, len(d.y11))  # rows neither method touched
    hold07 = np.arange(VALI_NUM, len(d.y07))
    done = runlog.done_keys(out, ("seed", "method"))
    for seed in SEEDS:
        if (seed, "retrain_notebook") in done:
            print(f"seed {seed}: already done")
            continue
        t0 = time.time()
        model, thres = detector.train(d.X_train, seed)
        s07 = detector.score(model, d.X07)
        s11 = detector.score(model, d.X11)

        def record(method: str, s07_, s11_, thres_, **extra):
            row = {
                "seed": seed,
                "method": method,
                "thres": thres_,
                "nb_auc_2011": metrics.notebook_auc(s11_, d.y11, thres_ * 1.5),
                **metrics.evaluate(s11_, d.y11, thres_, "y2011"),
                **metrics.evaluate(s11_[hold11], d.y11[hold11], thres_, "hold2011"),
                **metrics.evaluate(s07_[hold07], d.y07[hold07], thres_, "hold2007"),
                "seconds": round(time.time() - t0, 1),
                **extra,
            }
            runlog.append(out, row)
            print(seed, method, {k: round(row[k], 4) for k in ("y2011_auc", "hold2011_auc", "hold2007_auc")}, flush=True)

        record("no_update", s07, s11, thres)

        ex = owad.detect_and_explain(
            d.X07[:VALI_NUM], s07[:VALI_NUM], d.X11[:VALI_NUM], s11[:VALI_NUM], d.y11[:VALI_NUM], seed, budget
        )
        adapted = owad.adapt(ex, model, "official", seed=None)  # notebook: no re-seed here
        record("owad_official", detector.score(adapted, d.X07), detector.score(adapted, d.X11), thres,
               p_value=ex.p_value)

        model_re, thres_re = detector.train(np.concatenate([d.X07[:50_000], d.X11[:budget]]), seed)
        record("retrain_notebook", detector.score(model_re, d.X07), detector.score(model_re, d.X11), thres_re)
        print(f"seed {seed} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
