"""Comparing two gradients entry by entry (Section 9.3).

An entry passes when |a - b| <= atol + rtol * |b|, with b the reference.
Both the largest absolute error and the largest relative error are reported
for every tensor, because relative error alone is unstable near zero.
"""

from __future__ import annotations

import torch

from apc.model import Params

RTOL = 1e-10
ATOL = 1e-12


def compare(a: Params, b: Params, rtol: float = RTOL, atol: float = ATOL) -> list[dict]:
    """One row per tensor: layer, name, max_abs, max_rel and whether it passes."""
    rows = []
    for layer, (pa, pb) in enumerate(zip(a, b), start=1):
        for name, ta, tb in (("W", pa[0], pb[0]), ("b", pa[1], pb[1])):
            diff = (ta - tb).abs()
            rows.append({
                "layer": layer,
                "tensor": name,
                "max_abs": diff.max().item(),
                "max_rel": (diff / tb.abs().clamp_min(atol)).max().item(),
                "ok": bool((diff <= atol + rtol * tb.abs()).all()),
            })
    return rows


def all_ok(rows: list[dict]) -> bool:
    return all(r["ok"] for r in rows)