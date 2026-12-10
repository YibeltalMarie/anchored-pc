"""Step 1 checks on the network, the energy and the BP reference.

These use random inputs in float64, so they need no data download.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from apc import bp
from apc.model import (LAYER_SIZES, energy_per_image, energy_weight_grad, errors,
                       feedforward_state, init_params, output_logits)

D = torch.float64


def batch(n=16, seed=0, d_in=784, classes=10):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d_in, generator=gen, dtype=D)
    y = torch.randint(0, classes, (n,), generator=gen)
    return x, y


def test_init_shapes_and_bounds():
    params = init_params(0)
    assert len(params) == len(LAYER_SIZES) - 1
    for (W, b), fan_in, fan_out in zip(params, LAYER_SIZES[:-1], LAYER_SIZES[1:]):
        assert W.shape == (fan_out, fan_in) and b.shape == (fan_out,)
        bound = 1 / math.sqrt(fan_in)
        assert W.abs().max() <= bound and b.abs().max() <= bound


def test_same_seed_same_weights_different_seed_different_weights():
    a, b, c = init_params(3), init_params(3), init_params(4)
    assert all(torch.equal(p, q) for pa, pb in zip(a, b) for p, q in zip(pa, pb))
    assert not torch.equal(a[0][0], c[0][0])


def test_feedforward_state_has_zero_hidden_errors():
    params = init_params(0, dtype=D)
    x, _ = batch()
    hidden = feedforward_state(params, x)
    assert [z.shape[1] for z in hidden] == list(LAYER_SIZES[1:-1])
    for eps in errors(params, x, hidden):
        assert torch.all(eps == 0)


def test_feedforward_state_matches_bp_forward_pass():
    params = init_params(0, dtype=D)
    x, _ = batch()
    hidden = feedforward_state(params, x)
    assert torch.equal(output_logits(params, hidden, x), bp.forward(params, x))


@pytest.mark.parametrize("lam", [1.0, 0.1, 0.01])
def test_energy_at_feedforward_state_is_lambda_times_loss(lam):
    params = init_params(0, dtype=D)
    x, y = batch()
    hidden = feedforward_state(params, x)
    E = energy_per_image(params, x, hidden, y, lam)
    ce = F.cross_entropy(bp.forward(params, x), y, reduction="none")
    assert torch.allclose(E, lam * ce, rtol=0, atol=1e-14)


@pytest.mark.parametrize("lam", [1.0, 0.1])
def test_energy_weight_grad_at_feedforward_state(lam):
    """Hidden layers get exactly zero; the output layer gets lambda times BP.

    This is the t = 0 case of the anchor argument in Section 6.2.
    """
    params = init_params(0, dtype=D)
    x, y = batch()
    hidden = feedforward_state(params, x)
    g_E = energy_weight_grad(params, x, hidden, y, lam)
    g_bp = bp.grad(params, x, y)
    for gW, gb in g_E[:-1]:
        assert torch.all(gW == 0) and torch.all(gb == 0)
    for gE, gB in zip(g_E[-1], g_bp[-1]):
        assert torch.allclose(gE, lam * gB, rtol=1e-12, atol=1e-15)


def test_energy_of_one_image_ignores_the_others():
    """Each image has its own energy, so changing image 1 leaves image 0's energy alone."""
    params = init_params(0, dtype=D)
    x, y = batch(n=4)
    hidden = feedforward_state(params, x)
    hidden2 = [z.clone() for z in hidden]
    hidden2[0][1] += 1.0
    E1 = energy_per_image(params, x, hidden, y, 1.0)
    E2 = energy_per_image(params, x, hidden2, y, 1.0)
    assert E1[0] == E2[0] and E1[1] != E2[1]


def test_bp_gradient_matches_finite_differences():
    """Check the BP reference itself on a small network, in float64."""
    sizes = (6, 5, 4, 3)
    params = init_params(0, sizes=sizes, dtype=D)
    x, y = batch(n=8, d_in=6, classes=3)
    flat = [t.clone().requires_grad_(True) for pair in params for t in pair]

    def f(*ts):
        pairs = [(ts[i], ts[i + 1]) for i in range(0, len(ts), 2)]
        return bp.loss(pairs, x, y)

    assert torch.autograd.gradcheck(f, tuple(flat), eps=1e-6, atol=1e-8, rtol=1e-6)




def test_default_activation_is_tanh():
    """Spec Section 7.1 fixes tanh; this fails if the default changes by mistake."""
    from apc import model
    assert model.ACTIVATION == "tanh"