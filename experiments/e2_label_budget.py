"""E2 - OWAD against retraining under a paper-style protocol, across label budgets.

Protocol (paper Section V-A2, applied to the two shipped years):
  T0 = 2007: detector trained on the first 50,000 benign rows (the control set).
  T1 = 2011: stratified 50/50 split into validation and test halves (per seed).
  Treatment set = 50,000 random validation rows (control:treatment = 1:1),
  keeping their natural ~25% anomalies, which labelling must filter out.
  Label budgets = 1, 5, 10, 20, 30 % of the treatment set.

Methods, all spending the same label budget:
  no_update            the T0 detector, untouched
  retrain_uncertainty  label the rows closest to the threshold, retrain (paper's "Retrain")
  retrain_random       label random rows, retrain
  owad_<variant>       OWAD steps 1-3, then adaptation variant (see owadrepro/owad.py)
  owad_select_retrain  OWAD's selected rows (steps 1-3), then retrain from scratch
                       (the paper's "1 2 3 + Retraining", Table V)
  finetune_old_only    control: OWAD's adapter on the 2007 training rows only (no
                       2011 data, no labels), once per seed

Evaluation: the 2011 test half (never used for adaptation) and the 2007 rows
not used for training (does adaptation make the model forget 2007?).

Run:  python experiments/e2_label_budget.py [--seeds 0 1 2 3 4] [--budgets 0.01 0.05 ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import baselines, data, detector, metrics, owad, runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

OUT = "e2_label_budget.jsonl"
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_BUDGETS = [0.01, 0.05, 0.10, 0.20, 0.30]
OWAD_VARIANTS = ["official", "noreg", "anchorfix", "eq8"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    args = ap.parse_args()

    import_upstream()
    d = data.load_kyoto()
    done = runlog.done_keys(OUT, ("seed", "budget", "method"))

    for seed in args.seeds:
        split = data.clean_split(d, seed)
        X_tre = d.X11[split.treatment_idx]
        y_tre = d.y11[split.treatment_idx]
        y_test11 = d.y11[split.test11_idx]
        y_hold07 = d.y07[split.hold07_idx]
        n_tre = len(split.treatment_idx)

        t_seed = time.time()
        model, thres = detector.train(d.X_train, seed)
        s_con = detector.score(model, d.X_train)
        s_tre = detector.score(model, X_tre)

        def evaluate(m, thres_):
            out = metrics.evaluate(detector.score(m, d.X11, split.test11_idx), y_test11, thres_, "test2011")
            out.update(metrics.evaluate(detector.score(m, d.X07, split.hold07_idx), y_hold07, thres_, "hold2007"))
            return out

        def record(budget, method, t0, **fields):
            row = {"seed": seed, "budget": budget, "method": method, "seconds": round(time.time() - t0, 1), **fields}
            runlog.append(OUT, row)
            done.add((seed, budget, method))
            print(seed, budget, method, row.get("test2011_auc"), row.get("hold2007_auc"), flush=True)

        if (seed, 0.0, "no_update") not in done:
            t0 = time.time()
            record(0.0, "no_update", t0, thres=thres, n_labelled=0, **evaluate(model, thres))

        ex = None
        for frac in args.budgets:
            rng = np.random.default_rng([seed, int(round(frac * 1000))])  # same draw on resume
            budget = int(round(frac * n_tre))
            todo = {m for m in ["retrain_uncertainty", "retrain_random", "owad_select_retrain"]
                    + [f"owad_{v}" for v in OWAD_VARIANTS] if (seed, frac, m) not in done}
            if not todo:
                continue

            # --- retraining baselines
            for method, pick in (
                ("retrain_uncertainty", baselines.uncertainty_pick(s_tre, thres, budget)),
                ("retrain_random", baselines.random_pick(n_tre, budget, rng)),
            ):
                if method not in todo:
                    continue
                t0 = time.time()
                normal, n_anom = baselines.label_and_filter(pick, y_tre)
                m, th = baselines.retrain(d.X_train, X_tre[normal], seed)
                record(frac, method, t0, thres=th, n_labelled=int(len(pick)), n_new_normal=int(len(normal)),
                       n_anomalies_filtered=n_anom, **evaluate(m, th))

            # --- OWAD: detection and explanation once per seed, selection per budget
            if any(m.startswith("owad") for m in todo):
                if ex is None:
                    t0 = time.time()
                    ex = owad.detect_and_explain(d.X_train, s_con, X_tre, s_tre, y_tre, seed, budget)
                    explain_seconds = round(time.time() - t0, 1)
                sel = owad.select(ex, X_tre, y_tre, budget)
                for variant in OWAD_VARIANTS:
                    method = f"owad_{variant}"
                    if method not in todo:
                        continue
                    t0 = time.time()
                    adapted = owad.adapt(ex, model, variant, seed)
                    record(frac, method, t0, thres=thres, p_value=ex.p_value, explain_seconds=explain_seconds,
                           **sel, **evaluate(adapted, thres))
                if "owad_select_retrain" in todo:
                    t0 = time.time()
                    m, th = detector.train(owad.kept_rows(ex), seed)
                    record(frac, "owad_select_retrain", t0, thres=th, **sel, **evaluate(m, th))

        # --- control: OWAD's adapter fed with 2007 training rows only (no 2011 data,
        # no labels). If this alone improves the 2011 AUC, part of OWAD's gain is
        # just extra training of an under-trained detector, not adaptation.
        if (seed, 0.0, "finetune_old_only") not in done:
            if ex is None:
                ex = owad.detect_and_explain(d.X_train, s_con, X_tre, s_tre, y_tre, seed,
                                             int(round(args.budgets[0] * n_tre)))
            t0 = time.time()
            ex.sh.calibrator.X_con = ex.X_con
            ex.sh.remain_X = ex.X_con
            adapted = owad.adapt(ex, model, "official", seed)
            record(0.0, "finetune_old_only", t0, thres=thres, n_labelled=0, **evaluate(adapted, thres))
        print(f"seed {seed} done in {time.time() - t_seed:.0f} s", flush=True)


if __name__ == "__main__":
    main()
