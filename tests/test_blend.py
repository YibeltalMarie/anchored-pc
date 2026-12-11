"""Step 5 checks: clipping, the blend, norm matched BP and the diagnostics."""

import math

import pytest
import torch

from apc import bp
from apc.anchor import anchor_grad
from apc.blend import blend_grad, blend_parts, clip, mix, norm_matched_bp
from apc.diagnostics import cosine, layer_norms, norm, relative_difference
from apc.model import init_params
from apc.pc import pc_grad

D = torch.float64
SIZES = (20, 16, 12, 5)
T = 50


def setup(seed=0):
    params = init_params(seed, sizes=SIZES, dtype=D)
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(16, SIZES[0], generator=gen, dtype=D)
    y = torch.randint(0, SIZES[-1], (16,), generator=gen)
    return params, x, y


def same(a, b):
    return all(torch.equal(p, q) for pa, pb in zip(a, b) for p, q in zip(pa, pb))


# Clipping (Section 6.3)

def test_clip_cuts_a_long_gradient_to_c_and_keeps_its_direction():
    params, x, y = setup()
    g = bp.grad(params, x, y)
    c = norm(g) / 3
    clipped = clip(g, c)
    assert norm(clipped) == pytest.approx(c, rel=1e-12)
    assert cosine(clipped, g) == pytest.approx(1.0, abs=1e-12)


def test_clip_leaves_a_short_gradient_unchanged():
    params, x, y = setup()
    g = bp.grad(params, x, y)
    assert same(clip(g, norm(g) * 2), g)


def test_clip_of_a_zero_gradient_is_zero():
    params, x, y = setup()
    zero = [(torch.zeros_like(W), torch.zeros_like(b)) for W, b in params]
    out = clip(zero, 1.0)
    assert all(torch.all(t == 0) for pair in out for t in pair)


# The blend (Sections 6.3 and 9.3)

def test_beta_zero_is_exactly_the_anchor():
    params, x, y = setup()
    assert same(blend_grad(params, x, y, 0.0, T), anchor_grad(params, x, y))


def test_beta_one_is_exactly_standard_pc():
    params, x, y = setup()
    assert same(blend_grad(params, x, y, 1.0, T), pc_grad(params, x, y, T=T))


def test_beta_half_is_the_average_of_the_two_parts():
    params, x, y = setup()
    g_a, g_pc = blend_parts(params, x, y, T)
    avg = [((Wa + Wp) / 2, (ba + bp_) / 2) for (Wa, ba), (Wp, bp_) in zip(g_a, g_pc)]
    assert relative_difference(mix(g_a, g_pc, 0.5), avg) < 1e-14


@pytest.mark.parametrize("beta", [-0.1, 1.1])
def test_beta_outside_zero_one_is_refused(beta):
    params, x, y = setup()
    g_a, g_pc = blend_parts(params, x, y, T)
    with pytest.raises(ValueError):
        mix(g_a, g_pc, beta)


# Norm matched BP (Section 6.5)

def test_norm_matched_bp_has_bp_direction_and_the_clipped_blend_norm():
    params, x, y = setup()
    beta = 0.5
    g_blend = blend_grad(params, x, y, beta, T)
    c = norm(g_blend) / 2
    g_nm, skipped = norm_matched_bp(params, x, y, beta, T, c)
    assert not skipped
    assert norm(g_nm) == pytest.approx(norm(clip(g_blend, c)), rel=1e-12)
    assert cosine(g_nm, bp.grad(params, x, y)) == pytest.approx(1.0, abs=1e-12)


def test_norm_matched_bp_skips_when_the_bp_gradient_is_zero():
    """With all weights zero the logits are uniform. Labels spread evenly over the
    classes then make the output bias gradient zero, and zero weights make every
    other gradient zero, so the step must be skipped."""
    params, x, _ = setup()
    zero_params = [(torch.zeros_like(W), torch.zeros_like(b)) for W, b in params]
    k = SIZES[-1]
    n = k * (len(x) // k)
    x_even, y_even = x[:n], torch.arange(n) % k
    g, skipped = norm_matched_bp(zero_params, x_even, y_even, 0.5, T, c=1.0)
    assert skipped and norm(g) == 0.0


# Diagnostics (Section 10)

def test_cosine_and_relative_difference_by_hand():
    params, x, y = setup()
    g = bp.grad(params, x, y)
    neg = [(-W, -b) for W, b in g]
    zero = [(torch.zeros_like(W), torch.zeros_like(b)) for W, b in g]
    assert cosine(g, g) == pytest.approx(1.0, abs=1e-12)
    assert cosine(g, neg) == pytest.approx(-1.0, abs=1e-12)
    assert cosine(g, zero) == 0.0
    assert relative_difference(neg, g) == pytest.approx(2.0, rel=1e-12)


def test_layer_norms_add_up_to_the_global_norm():
    params, x, y = setup()
    g = bp.grad(params, x, y)
    total = math.sqrt(sum(r["W"] ** 2 + r["b"] ** 2 for r in layer_norms(g)))
    assert total == pytest.approx(norm(g), rel=1e-12)