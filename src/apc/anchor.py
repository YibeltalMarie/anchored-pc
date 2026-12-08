"""The exact PC anchor (Song et al., 2020; spec Section 6.2).

Inference starts at the feedforward state, where every hidden error is zero,
and takes steps of size 1 on the energy E_1. The output error then travels
down the network one layer per step. The weights of layer L - k are read at
step k, at the moment the error reaches that layer and equals the negative
backprop error. The result equals the BP gradient exactly.
"""

from __future__ import annotations

import torch

from apc.model import Params, energy_activity_grad, energy_weight_grad, feedforward_state


def anchor_grad(params: Params, x: torch.Tensor, y: torch.Tensor,
                step: float = 1.0) -> Params:
    """The anchor gradient g_A, which equals the BP gradient when step = 1.

    The step argument exists only for testing: with another step size the
    gradient of layer L - k comes out as step**k times the BP gradient,
    which is condition C3 of Song et al.
    """
    L = len(params)
    hidden = feedforward_state(params, x)
    grads: list = [None] * L
    for k in range(L):
        layer = L - k  # layers counted from 1, so k = 0 reads the output layer
        grads[layer - 1] = energy_weight_grad(params, x, hidden, y, lam=1.0)[layer - 1]
        if k < L - 1:
            dz = energy_activity_grad(params, x, hidden, y, lam=1.0)
            hidden = [z - step * d for z, d in zip(hidden, dz)]
    return grads