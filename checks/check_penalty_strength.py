"""How hard does the released penalty pull, and in which direction? On the real model.

``check_regulariser.py`` shows the effect of ``p.clone()`` without ``.detach()`` on a
toy network: the penalty's gradient is multiplied by (1 - init_thres). That factor
is 0 for a true anchor, 1e-5 for ``init_thres = 1-1e-5``, but 100,000 for the
released ``init_thres = 1-1e5 = -99999``. So as released the penalty's gradient is
not zero. Upstream, however, divides the penalty by its own detached value::

    Loss = D / D.detach() + reg_wgt * R / R.detach()
    R    = sum_i || (p_i - init_thres * old_i) * w_i ||      (old_i = p_i.clone(), linked)

and R is itself about 100,000 times larger, so the factor cancels. This script
measures what is left, on the Kyoto detector of seed 0 after the released
adaptation (10% label budget, as in E2), on one batch of 1,024 kept rows:

* the size of the penalty's gradient relative to the data term's gradient;
* its direction: cosine with (p - old) (positive = descent pulls p back towards
  the old weights, an anchor) and with p (positive = descent shrinks the weights).

Four penalties are compared, all with upstream's weights w and reg_wgt:
released (-99999, linked copy), the typo fixed (1-1e-5, linked), a true anchor
(1, linked) and a true anchor with ``.detach()`` (1, constant copy).

Second part, for E2b's importance comparison: the two importance estimates for
the same selection, the released one (Omega = w^2) and Eq. 8, each scaled to a
maximum of 1 as in ``adapt_paper``. Reported: whether they rank the parameters
alike (Spearman, overlap of the top 1%), how much of the total each puts on each
of the 16 parameter tensors (and the mask upstream multiplies that tensor by),
and how large each penalty is for the move the released adaptation made, i.e.
how strong a given lambda_3 is with each estimate.

Writes results/check_penalty_strength.json.   Run:  python checks/check_penalty_strength.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from owadrepro import data, detector, owad, runlog  # noqa: E402
from owadrepro.compat import import_upstream  # noqa: E402

SEED, BUDGET = 0, 0.10
CASES = [  # (name, init_thres, copy linked to p like upstream's p.clone())
    ("released: init_thres = 1-1e5, p.clone()", 1 - 1e5, True),
    ("typo fixed: init_thres = 1-1e-5, p.clone()", 1 - 1e-5, True),
    ("true anchor: init_thres = 1, p.clone()", 1.0, True),
    ("true anchor with detach: init_thres = 1, p.clone().detach()", 1.0, False),
]


def flat_grad(net) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in net.parameters()])


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))


def compare_importance(ex, model, w, move: torch.Tensor) -> dict:
    """The released importance (w^2) against Eq. 8, both scaled to a maximum of 1 as in adapt_paper."""
    from scipy.stats import spearmanr

    m_c = np.clip(1.0 - ex.sh.M_c.detach().cpu().numpy(), 0.0, 1.0)
    per_tensor = {"eq8": owad.eq8_importance(model, ex.X_con, m_c), "released": [wi ** 2 for wi in w]}
    flat = {k: torch.cat([o.reshape(-1) for o in v]) for k, v in per_tensor.items()}
    scaled = {k: f / f.max() for k, f in flat.items()}
    top = max(1, flat["eq8"].numel() // 100)
    top_eq8 = set(torch.topk(flat["eq8"], top).indices.tolist())
    top_rel = set(torch.topk(flat["released"], top).indices.tolist())
    mask_used = (1 - ex.sh.M_c).detach().cpu().numpy()[::10]  # upstream multiplies tensor j by mask_used[j]
    penalty = {k: float((s * move ** 2).sum()) for k, s in scaled.items()}
    res = {
        "n_parameters": int(flat["eq8"].numel()),
        "spearman_all_parameters": float(spearmanr(flat["eq8"].numpy(), flat["released"].numpy()).correlation),
        "top1pct_overlap": len(top_eq8 & top_rel) / top,
        "mean_of_scaled_omega": {k: float(s.mean()) for k, s in scaled.items()},
        "penalty_for_released_move": penalty,
        "released_over_eq8_penalty": penalty["released"] / penalty["eq8"],
        "tensors": [],
    }
    tot = {k: float(f.sum()) for k, f in flat.items()}
    for j, (name, p) in enumerate(model.named_parameters()):
        res["tensors"].append({"tensor": name, "size": int(p.numel()), "upstream_mask": float(mask_used[j]),
                               "share_eq8": float(per_tensor["eq8"][j].sum()) / tot["eq8"],
                               "share_released": float(per_tensor["released"][j].sum()) / tot["released"]})
    print(f"\nimportance, {res['n_parameters']} parameters: Spearman(Eq. 8, released) "
          f"{res['spearman_all_parameters']:+.2f}; top-1% overlap {res['top1pct_overlap']:.2f}; mean of scaled Omega "
          f"Eq. 8 {res['mean_of_scaled_omega']['eq8']:.2e}, released {res['mean_of_scaled_omega']['released']:.2e}; "
          f"penalty for the released move, released / Eq. 8 = {res['released_over_eq8_penalty']:.2f}")
    for t in res["tensors"]:
        print(f"  {t['tensor']:22s} {t['size']:7d}  upstream mask {t['upstream_mask']:.2f}  "
              f"share Eq. 8 {t['share_eq8']:.3f}  share released {t['share_released']:.3f}")
    return res


def main() -> None:
    up = import_upstream()
    reg_wgt = up.utils.get_params("ShiftAdapter")["reg_wgt"]
    d = data.load_kyoto()
    split = data.clean_split(d, SEED)
    X_tre, y_tre = d.X11[split.treatment_idx], d.y11[split.treatment_idx]
    n_tre = len(split.treatment_idx)
    model, _ = detector.train(d.X_train, SEED)
    s_con, s_tre = detector.score(model, d.X_train), detector.score(model, X_tre)
    ex = owad.detect_and_explain(d.X_train, s_con, X_tre, s_tre, y_tre, SEED, int(round(0.01 * n_tre)))
    owad.select(ex, X_tre, y_tre, int(round(BUDGET * n_tre)))
    w = owad.released_importance(ex, model)  # upstream's own weights for this selection
    adapted = owad.adapt(ex, model, "official", seed=SEED)  # the point where the penalty is evaluated

    old = [p.detach().clone() for p in model.parameters()]
    net = copy.deepcopy(adapted)
    net.train()
    xb = torch.from_numpy(np.ascontiguousarray(ex.sh.remain_X[:1024], dtype=np.float32))
    p_now = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
    p_old = torch.cat([o.reshape(-1) for o in old])

    net.zero_grad()
    mse = torch.nn.functional.mse_loss(net(xb), xb)
    (mse / mse.detach()).backward()
    g_data = flat_grad(net)

    out = {"seed": SEED, "budget": BUDGET, "reg_wgt": reg_wgt,
           "data_term_grad_norm": float(g_data.norm()),
           "relative_weight_change": float((p_now - p_old).norm() / p_old.norm()),
           "cases": []}
    print(f"data term: gradient norm {out['data_term_grad_norm']:.3e}; "
          f"weights moved {out['relative_weight_change']:.2e} of their norm during adaptation")
    for name, c, linked in CASES:
        net.zero_grad()
        reg = torch.zeros(())
        for p, o, wi in zip(net.parameters(), old, w):
            anchor = o + (p - p.detach()) if linked else o  # linked: value = old, gradient flows to p
            reg = reg + torch.norm((p - anchor * c) * wi)
        (reg_wgt * reg / reg.detach()).backward()
        g = flat_grad(net)
        row = {"case": name, "init_thres": c, "linked_copy": linked,
               "penalty_grad_norm": float(g.norm()),
               "ratio_to_data_term": float(g.norm() / g_data.norm()),
               "cos_with_p_minus_old": cosine(g, p_now - p_old) if g.norm() > 0 else 0.0,
               "cos_with_p": cosine(g, p_now) if g.norm() > 0 else 0.0}
        out["cases"].append(row)
        print(f"{name:62s} | grad {row['penalty_grad_norm']:.3e} | ratio to data term "
              f"{row['ratio_to_data_term']:.2e} | cos(p - old) {row['cos_with_p_minus_old']:+.2f} | "
              f"cos(p) {row['cos_with_p']:+.2f}")
    out["importance"] = compare_importance(ex, model, w, p_now - p_old)
    runlog.path("check_penalty_strength.json").write_text(json.dumps(out, indent=2) + "\n")
    print("written results/check_penalty_strength.json")


if __name__ == "__main__":
    main()
