"""Standard predictive coding inference and the convergence checks (Sections 6.1, 9.1, 9.2)."""

from __future__ import annotations

import math

import torch

from apc.model import Params, energy_activity_grad, energy_weight_grad, feedforward_state

T_CANDIDATES = (50, 100, 200, 400, 800)
ACTIVITY_TOL = 1e-3
GRAD_TOL = 1e-2
FLOOR = 1e-12


def flatten(params: Params) -> list[torch.Tensor]:
    """[(W_1, b_1), ...] as one flat list [W_1, b_1, ...]."""
    return [t for pair in params for t in pair]


def global_norm(tensors: list[torch.Tensor]) -> float:
    """Square root of the sum of squares of every entry in every tensor."""
    return math.sqrt(sum(float((t.double() ** 2).sum()) for t in tensors))


def relax(params: Params, x: torch.Tensor, y: torch.Tensor, lam: float, eta: float,
          steps: int, hidden: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
    """Run `steps` inference steps z <- z - eta * dE/dz with the weights fixed.

    Starts from `hidden`, or from the feedforward state when hidden is None.
    """
    if hidden is None:
        hidden = feedforward_state(params, x)
    for _ in range(steps):
        dz = energy_activity_grad(params, x, hidden, y, lam)
        hidden = [z - eta * d for z, d in zip(hidden, dz)]
    return hidden


def relax_and_read(params: Params, x: torch.Tensor, y: torch.Tensor, T: int,
                   eta: float = 0.1, lam: float = 1.0,
                   check: bool = False) -> tuple[Params, dict | None]:
    """Relax E_lam for T steps from the feedforward state and read the weight gradient.

    With check=True, inference also continues from step T to 2T and the two
    criteria of Section 9.1 are applied. The gradient returned is always the
    one at step T, so checking never changes the update. Norms are global
    over every layer and every image in the batch.
    """
    z0 = feedforward_state(params, x)
    a0 = global_norm(energy_activity_grad(params, x, z0, y, lam)) if check else 0.0
    zT = relax(params, x, y, lam, eta, T, z0)
    g_T = energy_weight_grad(params, x, zT, y, lam)
    if not check:
        return g_T, None
    z2T = relax(params, x, y, lam, eta, T, zT)
    gT, g2T = flatten(g_T), flatten(energy_weight_grad(params, x, z2T, y, lam))
    a2T = global_norm(energy_activity_grad(params, x, z2T, y, lam))
    g2T_norm = global_norm(g2T)
    activity_ratio = a2T / max(a0, FLOOR)
    grad_change = global_norm([a - b for a, b in zip(g2T, gT)]) / max(g2T_norm, FLOOR)
    return g_T, {
        "T": T,
        "activity_ratio": activity_ratio,
        "grad_change": grad_change,
        "floored": a0 < FLOOR or g2T_norm < FLOOR,
        "passed": activity_ratio <= ACTIVITY_TOL and grad_change <= GRAD_TOL,
    }


def pc_grad(params: Params, x: torch.Tensor, y: torch.Tensor, T: int,
            eta: float = 0.1, lam: float = 1.0) -> Params:
    """Weight gradient of E_lam at the state reached after T steps.

    With lam = 1 this is g_PC (Section 6.1). Weak nudge calls it with a
    small lam and divides by lam.
    """
    return relax_and_read(params, x, y, T, eta, lam)[0]


def convergence(params: Params, x: torch.Tensor, y: torch.Tensor, T: int,
                eta: float = 0.1, lam: float = 1.0) -> dict:
    """The two criteria of Section 9.1 on one batch."""
    return relax_and_read(params, x, y, T, eta, lam, check=True)[1]

def choose_T(snapshots: list[Params], batches: list[tuple[torch.Tensor, torch.Tensor]],
             eta: float = 0.1, lam: float = 1.0,
             candidates: tuple[int, ...] = T_CANDIDATES) -> dict:
    """The rule of Section 9.2.

    T is the smallest candidate for which every batch passes at every
    snapshot. A candidate stops at its first failure, except the largest,
    which is always checked in full so its failure rate can be reported.
    If no candidate passes, the largest is used.
    """
    rows: list[dict] = []
    for T in candidates:
        last = T == candidates[-1]
        failures, checked = 0, 0
        for s, params in enumerate(snapshots):
            for b, (x, y) in enumerate(batches):
                r = convergence(params, x, y, T, eta, lam)
                rows.append({"snapshot": s, "batch": b, **r})
                checked += 1
                failures += not r["passed"]
                if failures and not last:
                    break
            if failures and not last:
                break
        if failures == 0:
            return {"T": T, "passed": True, "failure_rate": 0.0, "rows": rows}
    return {"T": candidates[-1], "passed": False, "failure_rate": failures / checked, "rows": rows}