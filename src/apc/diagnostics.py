"""Gradient diagnostics (Section 10). Denominators are protected by FLOOR."""

from __future__ import annotations

from apc.model import Params
from apc.pc import flatten, global_norm

FLOOR = 1e-12


def norm(g: Params) -> float:
    """Global L2 norm over every weight and bias."""
    return global_norm(flatten(g))


def dot(a: Params, b: Params) -> float:
    return sum(float((p.double() * q.double()).sum()) for p, q in zip(flatten(a), flatten(b)))


def cosine(a: Params, b: Params) -> float:
    """a . b / max(|a| |b|, FLOOR)."""
    return dot(a, b) / max(norm(a) * norm(b), FLOOR)


def relative_difference(a: Params, b: Params) -> float:
    """|a - b| / max(|b|, FLOOR), with b the reference."""
    diff = [p.double() - q.double() for p, q in zip(flatten(a), flatten(b))]
    return global_norm(diff) / max(norm(b), FLOOR)


def layer_norms(g: Params) -> list[dict]:
    """Norm of each layer's weight and bias gradient."""
    return [{"layer": l, "W": global_norm([W]), "b": global_norm([b])}
            for l, (W, b) in enumerate(g, start=1)]