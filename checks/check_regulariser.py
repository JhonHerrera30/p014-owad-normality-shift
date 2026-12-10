"""Why the released weight-consolidation penalty cannot anchor the parameters.

Upstream ``ShiftHunter._adapter_tab`` stores the old parameters with
``init_params.append(p.clone())`` - without ``.detach()`` - and builds the penalty
from ``p - init_params[i] * init_thres``. A clone that is not detached stays in
the autograd graph, so back-propagation also flows into ``p`` *through the old
copy*. The gradient of the difference with respect to ``p`` is then
(1 - init_thres) instead of 1:

* init_thres = 1 (a true anchor):     the penalty's gradient is exactly zero;
* init_thres = 1 - 1e-5 (the likely intent): scaled down by 100,000;
* init_thres = 1 - 1e5 = -99999 (released): the penalty measures distance from
  -99,999 x the old weights, and its gradient pushes towards -99,999 x the old
  weights, not towards them.

This script reproduces upstream's penalty term on a small network and measures
its gradient, with and without ``.detach()``.

Run:  python checks/check_regulariser.py
"""
from __future__ import annotations

import torch
import torch.nn as nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 8))
omega = [torch.rand_like(p) for p in net.parameters()]


def penalty_grad(init_thres: float, detach: bool) -> float:
    """Norm of d(penalty)/d(params) after one small parameter change, upstream-style."""
    model = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 8))
    model.load_state_dict(net.state_dict())
    init = [p.clone().detach() if detach else p.clone() for p in model.parameters()]  # upstream: p.clone()
    with torch.no_grad():  # one optimiser step's worth of change
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    reg = torch.tensor(0.0)
    for i, p in enumerate(model.parameters()):
        reg = reg + torch.norm((p - init[i] * init_thres) * omega[i])  # upstream's expression
    model.zero_grad()
    reg.backward()
    return float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())))


def main() -> None:
    print(f"{'init_thres':>14} | {'grad, as released (clone)':>26} | {'grad, with detach()':>20}")
    for c in (1.0, 1 - 1e-5, 1 - 1e5):
        print(f"{c:>14.5f} | {penalty_grad(c, detach=False):>26.3e} | {penalty_grad(c, detach=True):>20.3e}")
    assert penalty_grad(1.0, detach=False) == 0.0, "expected an exactly zero gradient for a true anchor"
    print("confirmed: without detach(), a true anchor (init_thres = 1) gives the penalty zero gradient")


if __name__ == "__main__":
    main()
