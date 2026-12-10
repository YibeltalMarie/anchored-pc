"""Step 4 checks: weak nudge PC (Sections 6.4, 6.6 and 9.3)."""

import pytest
import torch

from apc import bp
from apc.model import init_params
from apc.nudge import nudge_grad
from apc.pc import flatten, global_norm, pc_grad

D = torch.float64
T = 200


def batch(n=32, seed=0, d_in=784, classes=10, dtype=D):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d_in, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randint(0, classes, (n,), generator=gen)
    return x, y


def rel_dist(a, b):
    fa, fb = flatten(a), flatten(b)
    return global_norm([p.double() - q.double() for p, q in zip(fa, fb)]) / global_norm(fb)


def test_lambda_one_is_exactly_standard_pc():
    """Section 6.6: with the same T, eta and start, G(1) = g_PC exactly."""
    params = init_params(0, dtype=D)
    x, y = batch()
    for a, b in zip(flatten(nudge_grad(params, x, y, 1.0, T)), flatten(pc_grad(params, x, y, T))):
        assert torch.equal(a, b)


def test_distance_to_bp_shrinks_in_proportion_to_lambda():
    """Millidge et al.: the gap to BP grows about linearly in lambda."""
    params = init_params(0, dtype=D)
    x, y = batch()
    g_bp = bp.grad(params, x, y)
    d_small = rel_dist(nudge_grad(params, x, y, 0.01, T), g_bp)
    d_large = rel_dist(nudge_grad(params, x, y, 0.1, T), g_bp)
    assert d_small < d_large
    assert 0.08 < d_small / d_large < 0.12


def test_float32_stays_close_to_float64_at_small_lambda():
    """Section 9.3: dividing by a small lambda magnifies rounding error; check it stays small."""
    p64 = init_params(0, dtype=torch.float64)
    p32 = init_params(0, dtype=torch.float32)
    x64, y = batch()
    g64 = nudge_grad(p64, x64, y, 0.01, T)
    g32 = nudge_grad(p32, x64.float(), y, 0.01, T)
    assert rel_dist(g32, g64) < 1e-2


@pytest.mark.parametrize("lam", [0.0, -0.1])
def test_non_positive_lambda_is_refused(lam):
    params = init_params(0, dtype=D)
    x, y = batch(n=4)
    with pytest.raises(ValueError):
        nudge_grad(params, x, y, lam, T)