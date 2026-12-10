"""Weak nudge PC (Millidge et al., 2023; spec Section 6.4).

Inference relaxes E_lam from the feedforward state, where lam is the weight
on the output loss. The weight gradient at the relaxed state is divided by
lam. As lam shrinks this approaches the BP gradient; at lam = 1 it is
standard PC. The free phase term of the general formula is zero here,
because E_0 is minimized by the feedforward state (Section 6.4).
"""

from __future__ import annotations

import torch

from apc.model import Params
from apc.pc import pc_grad

NUDGE_LAMBDAS = (0.01, 0.1, 0.25, 0.5, 0.75)


def nudge_grad(params: Params, x: torch.Tensor, y: torch.Tensor, lam: float, T: int,
               eta: float = 0.1) -> Params:
    """g_M(lam) = (1 / lam) * dE_lam/dtheta at the state reached after T steps.

    Use the T recorded for this lam (Section 9.2). At lam = 1, pass T_PC so
    the result is the standard PC gradient from the same trajectory.
    """
    if lam <= 0:
        raise ValueError("lam must be positive; lam = 0 is a limit, never computed")
    g = pc_grad(params, x, y, T=T, eta=eta, lam=lam)
    return [(W / lam, b / lam) for W, b in g]