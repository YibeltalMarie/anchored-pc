"""Step 3 checks: standard PC inference, convergence criteria and choosing T."""

import itertools

import pytest
import torch

from apc import bp, model
from apc.model import energy_per_image, feedforward_state, init_params
from apc.pc import choose_T, convergence, global_norm, pc_grad, relax

D = torch.float64


def batch(n=32, seed=0, d_in=784, classes=10):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d_in, generator=gen, dtype=D)
    y = torch.randint(0, classes, (n,), generator=gen)
    return x, y


def test_global_norm_by_hand():
    assert global_norm([torch.tensor([3.0, 4.0]), torch.tensor([12.0])]) == pytest.approx(13.0)


def test_relax_with_zero_steps_is_the_feedforward_state():
    params = init_params(0, dtype=D)
    x, y = batch()
    for a, b in zip(relax(params, x, y, 1.0, 0.1, 0), feedforward_state(params, x)):
        assert torch.equal(a, b)


def test_relaxing_lowers_the_energy():
    params = init_params(0, dtype=D)
    x, y = batch()
    start = energy_per_image(params, x, feedforward_state(params, x), y, 1.0).sum()
    end = energy_per_image(params, x, relax(params, x, y, 1.0, 0.1, 30), y, 1.0).sum()
    assert end < start


def test_each_image_relaxes_independently():
    """Relaxing two images together equals relaxing each alone (the batch rule)."""
    params = init_params(0, dtype=D)
    x, y = batch(n=2)
    together = relax(params, x, y, 1.0, 0.1, 20)
    for i in range(2):
        alone = relax(params, x[i:i + 1], y[i:i + 1], 1.0, 0.1, 20)
        for zt, za in zip(together, alone):
            assert torch.allclose(zt[i:i + 1], za, rtol=1e-12, atol=1e-14)


def test_pc_grad_with_no_inference_is_bp_on_the_output_layer_only():
    params = init_params(0, dtype=D)
    x, y = batch()
    g = pc_grad(params, x, y, T=0)
    g_bp = bp.grad(params, x, y)
    for gW, gb in g[:-1]:
        assert torch.all(gW == 0) and torch.all(gb == 0)
    assert torch.allclose(g[-1][0], g_bp[-1][0], rtol=1e-12, atol=1e-15)


def test_convergence_passes_with_a_long_run_and_fails_with_one_step(monkeypatch):
    monkeypatch.setattr(model, "ACTIVATION", "tanh")
    params = init_params(0, dtype=D)
    x, y = batch()
    long = convergence(params, x, y, T=400)
    short = convergence(params, x, y, T=1)
    assert long["passed"] and long["activity_ratio"] < 1e-6
    assert not short["passed"]


def test_relu_inference_stalls_at_the_corner(monkeypatch):
    """Documents the step 3 finding: with ReLU the activity ratio stays far above 1e-3."""
    monkeypatch.setattr(model, "ACTIVATION", "relu")
    params = init_params(0, dtype=D)
    x, y = batch()
    assert convergence(params, x, y, T=400)["activity_ratio"] > 1e-2


def test_choose_T_picks_the_smallest_passing_candidate(monkeypatch):
    monkeypatch.setattr(model, "ACTIVATION", "tanh")
    params = init_params(0, dtype=D)
    batches = [batch(seed=s) for s in range(2)]
    result = choose_T([params], batches, candidates=(1, 400))
    assert result["T"] == 400 and result["passed"] and result["failure_rate"] == 0.0


def test_choose_T_falls_back_to_the_largest_candidate_and_reports_failures():
    params = init_params(0, dtype=D)
    result = choose_T([params], [batch()], candidates=(1, 2))
    assert result["T"] == 2 and not result["passed"] and result["failure_rate"] == 1.0


def test_sgd_leaves_its_input_alone_and_lowers_the_loss():
    params = init_params(0, dtype=D)
    x, y = batch()
    before = [(W.clone(), b.clone()) for W, b in params]
    trained = bp.sgd(params, itertools.repeat((x, y)), alpha=0.1, n_updates=20)
    assert all(torch.equal(a, c) for pa, pc_ in zip(params, before) for a, c in zip(pa, pc_))
    assert bp.loss(trained, x, y) < bp.loss(params, x, y)