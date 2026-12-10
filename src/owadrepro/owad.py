"""Running OWAD with the upstream classes, plus the variants of the ablation.

Upstream pipeline (``moudles/calibrator.py`` and ``moudles/shifthunter.py``):

1. ``Calibrator(..., method="Isotonic").set_calibrator(scores_control)``: isotonic
   regression maps each RMSE to the fraction of control samples scoring higher
   (an FPR at that threshold), clipped to [0, 1].
2. ``ShiftHunter.permu_test()``: permutation test (mlxtend, 1,000 rounds, seed 42)
   with a KL-divergence statistic on histograms of the calibrated outputs.
3. ``ShiftHunter.explainer(...)``: optimises the masks M_c, M_t (50 SGD steps),
   then keeps control rows with M_c <= 0.5 and labels at most ``label_num``
   treatment rows with the highest M_t, dropping those that are anomalies.
4. ``ShiftHunter.adapter(model)``: fine-tunes a copy of the detector on the kept
   rows, with a weight-consolidation regulariser.

Variants of step 4 (each changes one thing, so effects can be attributed):

* ``official``  - upstream as released.
* ``noreg``     - regulariser switched off (``reg_wgt=0``). If this matches
  ``official``, the released regulariser has no effect.
* ``anchorfix`` - ``init_thres = 1 - 1e-5`` instead of upstream's ``1 - 1e5``
  (which evaluates to -99999, so the "anchor" is -99999 x the old weights).
* ``eq8``       - ``anchorfix`` plus parameter importance computed as the
  paper's Eq. 8: for each control sample, zero the gradients, back-propagate the
  squared L2 norm of the output, accumulate m_i x grad^2. Upstream instead
  multiplies by the mask of the *parameter index* (``M[j]``), never zeroes
  gradients between samples, and does not square.

All four go through upstream's training loop, which stores the old parameters
with ``p.clone()`` and no ``.detach()``. That multiplies the penalty's gradient by
(1 - init_thres), so ``anchorfix`` and ``eq8`` cannot anchor either (see
``checks/check_regulariser.py``). ``adapt_paper`` below is the version that does.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .compat import import_upstream

VARIANTS = ("official", "noreg", "anchorfix", "eq8")


@dataclass
class Explained:
    sh: object  # upstream ShiftHunter, after explainer()
    p_value: float
    X_con: np.ndarray


def detect_and_explain(X_con, s_con, X_tre, s_tre, y_tre, seed: int, label_num: int) -> Explained:
    """Steps 1-3. ``y_tre`` is only used to simulate the human labelling."""
    up = import_upstream()
    up.utils.set_random_seed(seed)
    cb = up.Calibrator(X_con, method="Isotonic")
    cb.set_calibrator(np.asarray(s_con, dtype=np.float64), is_P_mal=True)
    sh = up.ShiftHunter(np.asarray(s_con, dtype=np.float64), np.asarray(s_tre, dtype=np.float64), cb, ad_type="Tab")
    p_value = float(sh.permu_test())
    up.utils.set_random_seed(seed)
    sh.explainer(X_tre, y_tre, label_num=label_num, verbose=False)
    return Explained(sh=sh, p_value=p_value, X_con=X_con)


def select(ex: Explained, X_tre, y_tre, label_num: int) -> dict:
    """Recompute the kept rows for a label budget (the masks do not depend on it).

    Mirrors upstream ``get_remain_X``: if more than ``label_num`` treatment rows
    are selected, only the ``label_num`` with the highest mask are labelled.
    """
    up = import_upstream()
    sh = ex.sh
    thr = up.utils.get_params("Eval")["discrete_thres"]
    sh.calibrator.X_con = ex.X_con  # the adapter overwrites this; restore it
    m_t = sh.M_t.detach().cpu().numpy()
    n_selected = int((m_t > thr).sum())
    remain_X, kept_con, new_normal = sh.get_remain_X(ex.X_con, X_tre, y_tre, thres=thr, label_num=label_num)
    sh.remain_X = remain_X
    n_labelled = n_selected if (label_num >= len(X_tre) or label_num >= n_selected) else label_num
    return {
        "n_selected": n_selected,
        "n_labelled": int(n_labelled),
        "n_new_normal": int(len(new_normal)),
        "n_anomalies_filtered": int(n_labelled - len(new_normal)),
        "n_control_kept": int(len(kept_con)),
        "n_control_removed": int(len(ex.X_con) - len(kept_con)),
    }


def eq8_importance(model, X_con: np.ndarray, m_c: np.ndarray, stride: int = 10) -> list[torch.Tensor]:
    """Parameter importance as in the paper's Eq. 8, on the old model.

    Omega_i = mean over control samples of  m * (d l(x) / d theta_i)^2,
    with l(x) = squared L2 norm of the model output (label-free, as in MAS).
    ``stride`` subsamples the control set like upstream's ``fast_wgt_est=10``.
    """
    net = copy.deepcopy(model)
    params = list(net.parameters())
    omega = [torch.zeros_like(p) for p in params]
    xs, ms = X_con[::stride], m_c[::stride]
    for x_np, m in zip(xs, ms):
        net.zero_grad(set_to_none=False)
        x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)[None, :])
        (net(x) ** 2).sum().backward()
        for o, p in zip(omega, params):
            o += float(m) * p.grad.detach() ** 2
    return [o / len(xs) for o in omega]


def adapt(ex: Explained, model, variant: str, seed: int | None):
    """Step 4 on a copy of ``model``. Returns the adapted model.

    ``seed=None`` keeps the RNG state as it is (the notebook calls the adapter
    right after the explainer without re-seeding).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    up = import_upstream()
    sh = ex.sh
    kwargs = {"verbose": False}
    if variant == "noreg":
        kwargs["reg_wgt"] = 0.0
    elif variant in ("anchorfix", "eq8"):
        kwargs["init_thres"] = 1 - 1e-5
    if variant == "eq8":
        m_c = np.clip(1.0 - sh.M_c.detach().cpu().numpy(), 0.0, 1.0)  # paper's m^c = 1 - upstream's M_c
        kwargs["param_weight"] = eq8_importance(model, ex.X_con, m_c)
    if seed is not None:
        up.utils.set_random_seed(seed)
    sh.adapter(model, **kwargs)
    return sh.model


def released_importance(ex: Explained, model) -> list[torch.Tensor]:
    """The parameter weights the released adapter computes, unchanged.

    Upstream's ``get_params_weight`` is a nested function inside ``_adapter_tab``,
    so it is reached by running the released adapter with ``steps=0``: it computes
    and stores ``self.param_weight`` and returns before any training step. It runs
    on the kept rows of the current selection (call ``select`` first). The adapter
    also overwrites ``calibrator.X_con``; it is restored here.
    """
    sh = ex.sh
    saved = sh.calibrator.X_con
    sh.adapter(model, steps=0, verbose=False)
    sh.calibrator.X_con = saved
    return [w.detach().clone() for w in sh.param_weight]


def adapt_paper(ex: Explained, model, lam: float, seed: int, omega_kind: str = "eq8"):
    """Step 4 as the paper describes it (Eq. 7 and 8), in our own loop.

    Same data (the kept rows), optimiser (SGD), learning rate, epochs, batch size
    and data term (MSE divided by its detached value, as upstream) as
    ``ShiftHunter._adapter_tab``. Three differences, each one the paper's text:

    * the anchor is the old parameters, **detached**, with no ``init_thres``
      factor (upstream's ``p.clone()`` keeps them in the autograd graph, which
      multiplies the penalty's gradient by (1 - ``init_thres``): no setting of
      ``init_thres`` gives an anchor, see ``checks/check_regulariser.py`` and
      ``checks/check_penalty_strength.py``);
    * the penalty is Eq. 7: lam * sum_i Omega_i (theta_i - theta_old_i)^2,
      not divided by its own value (that would be 0/0 at the first step);
    * Omega is Eq. 8 (``eq8_importance``), scaled so its maximum is 1, so ``lam``
      has the same meaning for every model.

    ``omega_kind="released"`` keeps everything else and swaps Eq. 8 for the
    importance the released code computes (``released_importance``), squared
    and scaled the same way. That isolates the effect of the importance estimate
    (difference 4 in docs/METHODS.md) with an anchor that works.

    With ``lam = 0`` this must match upstream's ``noreg`` variant (same seed, same
    batch order): ``e2b`` records both so the loop can be checked.
    """
    from torch.utils.data import DataLoader, TensorDataset

    up = import_upstream()
    sh = ex.sh
    ada = up.utils.get_params("ShiftAdapter")
    if omega_kind == "eq8":
        m_c = np.clip(1.0 - sh.M_c.detach().cpu().numpy(), 0.0, 1.0)
        omega = eq8_importance(model, ex.X_con, m_c)
    elif omega_kind == "released":
        # upstream's penalty is norm((p - anchor) * w): the weight on each squared
        # deviation is w ** 2, so that is the Omega it implies
        omega = [w ** 2 for w in released_importance(ex, model)]
    else:
        raise ValueError(f"unknown omega_kind {omega_kind!r}")
    top = max(float(o.max()) for o in omega) or 1.0
    omega = [o / top for o in omega]

    net = copy.deepcopy(model)
    net.train()
    anchor = [p.detach().clone() for p in net.parameters()]
    X = torch.from_numpy(np.ascontiguousarray(sh.remain_X, dtype=np.float32))
    up.utils.set_random_seed(seed)
    loader = DataLoader(TensorDataset(X, X), batch_size=ada["batch_size"], shuffle=True)
    opt = torch.optim.SGD(net.parameters(), lr=ada["lr"])
    for _ in range(ada["steps"]):
        for xb, _ in loader:
            mse = torch.nn.functional.mse_loss(net(xb), xb)
            penalty = sum((o * (p - a) ** 2).sum() for o, p, a in zip(omega, net.parameters(), anchor))
            loss = mse / mse.detach() + lam * penalty
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def kept_rows(ex: Explained) -> np.ndarray:
    """Control rows kept plus new normal rows: the training set of "OWAD-select + retrain"."""
    return ex.sh.remain_X
