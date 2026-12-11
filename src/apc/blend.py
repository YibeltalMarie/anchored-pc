"""The anchored blend, clipping and norm matched BP (Sections 6.3 and 6.5)."""

from __future__ import annotations

import torch

from apc.anchor import anchor_grad
from apc.diagnostics import FLOOR, norm
from apc.model import Params
from apc.pc import pc_grad


def scale(g: Params, s: float) -> Params:
    return [(s * W, s * b) for W, b in g]


def zeros_like(g: Params) -> Params:
    return [(torch.zeros_like(W), torch.zeros_like(b)) for W, b in g]


def clip(g: Params, c: float) -> Params:
    """g * min(1, c / |g|), using the global norm. A zero gradient stays zero."""
    n = norm(g)
    if n == 0.0:
        return zeros_like(g)
    return g if n <= c else scale(g, c / n)


def blend_parts(params: Params, x: torch.Tensor, y: torch.Tensor, T_pc: int,
                eta: float = 0.1) -> tuple[Params, Params]:
    """g_A and g_PC on the same batch, weights and starting state."""
    return anchor_grad(params, x, y), pc_grad(params, x, y, T=T_pc, eta=eta, lam=1.0)


def mix(g_a: Params, g_pc: Params, beta: float) -> Params:
    """g_beta = (1 - beta) g_A + beta g_PC (Section 6.3)."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    return [((1 - beta) * Wa + beta * Wp, (1 - beta) * ba + beta * bp_)
            for (Wa, ba), (Wp, bp_) in zip(g_a, g_pc)]


def blend_grad(params: Params, x: torch.Tensor, y: torch.Tensor, beta: float,
               T_pc: int, eta: float = 0.1) -> Params:
    """The unclipped blend. Both parts are always computed, so beta = 0 and
    beta = 1 test the formula itself (Section 9.3)."""
    return mix(*blend_parts(params, x, y, T_pc, eta), beta)


def norm_matched_from_parts(g_a: Params, g_pc: Params, beta: float,
                            c: float) -> tuple[Params, bool]:
    """g_A rescaled to the norm of clip(g_beta) (Section 6.5).

    Returns (gradient, skipped). If |g_A| is below FLOOR the step is skipped:
    the gradient is zero and skipped is True, so the caller can log it.
    """
    n_a = norm(g_a)
    if n_a < FLOOR:
        return zeros_like(g_a), True
    return scale(g_a, norm(clip(mix(g_a, g_pc, beta), c)) / n_a), False


def norm_matched_bp(params: Params, x: torch.Tensor, y: torch.Tensor, beta: float,
                    T_pc: int, c: float, eta: float = 0.1) -> tuple[Params, bool]:
    """Norm matched BP computed on the same batch and weights as the blend."""
    return norm_matched_from_parts(*blend_parts(params, x, y, T_pc, eta), beta, c)