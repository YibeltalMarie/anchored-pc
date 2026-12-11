"""Step 6b checks: the hand written energy gradients equal the autograd ones."""

import pytest
import torch

from apc import model
from apc.model import (energy_activity_grad, energy_activity_grad_autograd, energy_weight_grad,
                       energy_weight_grad_autograd, feedforward_state, init_params)

D = torch.float64


def state(seed=0, n=16):
    """A state away from equilibrium, so every error term is nonzero."""
    params = init_params(seed, dtype=D)
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 784, generator=gen, dtype=D)
    y = torch.randint(0, 10, (n,), generator=gen)
    hidden = [z + 0.3 * torch.randn(z.shape, generator=gen, dtype=D)
              for z in feedforward_state(params, x)]
    return params, x, hidden, y


def close(a, b):
    return all(torch.allclose(p, q, rtol=1e-10, atol=1e-13) for p, q in zip(a, b))


@pytest.mark.parametrize("activation", ["tanh", "relu", "softplus"])
@pytest.mark.parametrize("lam", [1.0, 0.1, 0.01])
def test_activity_gradient_matches_autograd(activation, lam, monkeypatch):
    monkeypatch.setattr(model, "ACTIVATION", activation)
    params, x, hidden, y = state()
    assert close(energy_activity_grad(params, x, hidden, y, lam),
                 energy_activity_grad_autograd(params, x, hidden, y, lam))


@pytest.mark.parametrize("activation", ["tanh", "relu", "softplus"])
@pytest.mark.parametrize("lam", [1.0, 0.1, 0.01])
def test_weight_gradient_matches_autograd(activation, lam, monkeypatch):
    monkeypatch.setattr(model, "ACTIVATION", activation)
    params, x, hidden, y = state()
    manual = [t for pair in energy_weight_grad(params, x, hidden, y, lam) for t in pair]
    auto = [t for pair in energy_weight_grad_autograd(params, x, hidden, y, lam) for t in pair]
    assert close(manual, auto)


def test_gradients_match_in_a_deeper_network():
    sizes = (20, 16, 12, 10, 8, 5)
    params = init_params(1, sizes=sizes, dtype=D)
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(8, 20, generator=gen, dtype=D)
    y = torch.randint(0, 5, (8,), generator=gen)
    hidden = [z + 0.3 * torch.randn(z.shape, generator=gen, dtype=D)
              for z in feedforward_state(params, x)]
    assert close(energy_activity_grad(params, x, hidden, y, 1.0),
                 energy_activity_grad_autograd(params, x, hidden, y, 1.0))
    manual = [t for pair in energy_weight_grad(params, x, hidden, y, 1.0) for t in pair]
    auto = [t for pair in energy_weight_grad_autograd(params, x, hidden, y, 1.0) for t in pair]
    assert close(manual, auto)