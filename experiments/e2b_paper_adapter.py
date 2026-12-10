"""E2b - OWAD's adaptation step as the paper describes it, and the two differences.

E2 showed that every adapter variant run through upstream's loop gives the same
result as switching the penalty off. checks/check_regulariser.py shows why: the
old parameters are stored with p.clone() and not detached, so the penalty's
gradient is multiplied by (1 - init_thres), zero for a true anchor. Here the
adaptation is run with ``owad.adapt_paper``: detached anchor, Eq. 7 penalty,
everything else as upstream. lam (the paper's lambda_3) is swept.

Two importance estimates (Omega in Eq. 7) are compared with that working anchor:

* ``eq8``      - the paper's Eq. 8 (``owad.eq8_importance``);
* ``released`` - what the released code computes (``owad.released_importance``),
                 squared and scaled the same way.

So the anchor term (METHODS difference 5 + 10) is tested by comparing lam > 0
with lam = 0, and the importance weighting (difference 4) by comparing the two
Omegas at the same lam.

Same protocol, seeds and selection as E2 (the explainer is re-run with the same
seed, so the kept rows are the same). lam = 0 at the 10% budget is a check that
our loop matches upstream's ``noreg`` variant from E2.

Run:  python experiments/e2b_paper_adapter.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import data, detector, metrics, owad, runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

OUT = "e2b_paper_adapter.jsonl"
SEEDS = [0, 1, 2, 3, 4]
BUDGETS = [0.01, 0.10, 0.30]
LAMS = [10.0, 100.0, 1000.0]
OMEGAS = ["eq8", "released"]
CHECK = (0.10, 0.0, "eq8")  # (budget, lam, omega) run once per seed to check the loop against upstream


def main() -> None:
    import_upstream()
    d = data.load_kyoto()
    # rows written before the "omega" field existed all used Eq. 8
    done = {(r["seed"], r["budget"], r["lam"], r.get("omega", "eq8")) for r in runlog.read(OUT)}
    for seed in SEEDS:
        todo = [(b, lam, om) for b in BUDGETS for lam in LAMS for om in OMEGAS] + [CHECK]
        todo = [t for t in todo if (seed, *t) not in done]
        if not todo:
            continue
        t_seed = time.time()
        split = data.clean_split(d, seed)
        X_tre, y_tre = d.X11[split.treatment_idx], d.y11[split.treatment_idx]
        y_test11, y_hold07 = d.y11[split.test11_idx], d.y07[split.hold07_idx]
        n_tre = len(split.treatment_idx)
        model, thres = detector.train(d.X_train, seed)
        s_con, s_tre = detector.score(model, d.X_train), detector.score(model, X_tre)
        ex = owad.detect_and_explain(d.X_train, s_con, X_tre, s_tre, y_tre, seed, int(round(BUDGETS[0] * n_tre)))
        for frac in sorted({b for b, _, _ in todo}):
            sel = owad.select(ex, X_tre, y_tre, int(round(frac * n_tre)))
            for lam, om in [(lam, om) for b, lam, om in todo if b == frac]:
                t0 = time.time()
                net = owad.adapt_paper(ex, model, lam, seed, omega_kind=om)
                row = {"seed": seed, "budget": frac, "lam": lam, "omega": om, "method": "owad_paper",
                       **sel, "thres": thres, "seconds": None}
                row.update(metrics.evaluate(detector.score(net, d.X11, split.test11_idx), y_test11, thres, "test2011"))
                row.update(metrics.evaluate(detector.score(net, d.X07, split.hold07_idx), y_hold07, thres, "hold2007"))
                row["seconds"] = round(time.time() - t0, 1)
                runlog.append(OUT, row)
                print(seed, frac, lam, om, row["test2011_auc"], row["hold2007_auc"], flush=True)
        print(f"seed {seed} done in {time.time() - t_seed:.0f} s", flush=True)


if __name__ == "__main__":
    main()
