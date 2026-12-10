"""Step 2 checks: the exact PC anchor equals backprop (Section 9.3)."""

import os

import pytest
import torch

from apc import bp, data, model
from apc.anchor import anchor_grad
from apc.compare import all_ok, compare
from apc.model import energy_activity_grad, energy_weight_grad, feedforward_state, init_params

D = torch.float64


def batch(n=32, seed=0, d_in=784, classes=10):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, d_in, generator=gen, dtype=D)
    y = torch.randint(0, classes, (n,), generator=gen)
    return x, y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_anchor_matches_bp(seed):
    params = init_params(seed, dtype=D)
    x, y = batch(seed=seed)
    rows = compare(anchor_grad(params, x, y), bp.grad(params, x, y))
    assert all_ok(rows), rows


def test_anchor_matches_bp_in_a_deeper_network():
    """The staggered readout works for any depth, here five weight layers."""
    sizes = (20, 16, 12, 10, 8, 5)
    params = init_params(0, sizes=sizes, dtype=D)
    x, y = batch(d_in=20, classes=5)
    assert all_ok(compare(anchor_grad(params, x, y), bp.grad(params, x, y)))


@pytest.mark.parametrize("activation", ["relu", "tanh", "softplus"])
def test_anchor_matches_bp_for_every_activation(activation, monkeypatch):
    """The anchor argument holds for every activation the model offers."""
    monkeypatch.setattr(model, "ACTIVATION", activation)
    params = init_params(0, dtype=D)
    x, y = batch()
    assert all_ok(compare(anchor_grad(params, x, y), bp.grad(params, x, y)))


def test_other_step_sizes_scale_each_layer_by_step_to_the_power_k():
    """Condition C3: with step s, layer L - k gets s**k times the BP gradient."""
    params = init_params(0, dtype=D)
    x, y = batch()
    s = 0.5
    g_a = anchor_grad(params, x, y, step=s)
    g_bp = bp.grad(params, x, y)
    L = len(params)
    scaled = [(s ** (L - l) * W, s ** (L - l) * b) for l, (W, b) in enumerate(g_bp, start=1)]
    assert all_ok(compare(g_a, scaled))
    assert not all_ok(compare(g_a, g_bp))


def test_reading_every_layer_at_the_last_step_does_not_match_bp():
    """The timing matters: reading all weights at one step breaks the equality."""
    params = init_params(0, dtype=D)
    x, y = batch()
    hidden = feedforward_state(params, x)
    for _ in range(len(params) - 1):
        dz = energy_activity_grad(params, x, hidden, y, lam=1.0)
        hidden = [z - d for z, d in zip(hidden, dz)]
    late = energy_weight_grad(params, x, hidden, y, lam=1.0)
    assert not all_ok(compare(late, bp.grad(params, x, y)))


def test_compare_flags_a_single_wrong_entry():
    params = init_params(0, dtype=D)
    x, y = batch()
    g = bp.grad(params, x, y)
    bad = [(W.clone(), b.clone()) for W, b in g]
    bad[0][0][3, 5] += 1e-6
    rows = compare(bad, g)
    assert not all_ok(rows)
    assert [r["ok"] for r in rows].count(False) == 1


ROOT = os.environ.get("APC_DATA_DIR")


@pytest.mark.skipif(ROOT is None, reason="set APC_DATA_DIR to run data tests")
def test_anchor_matches_bp_on_ten_mnist_batches():
    """The spec check: 10 fixed training batches, float64, every tensor."""
    train, _ = data.load_train_val(ROOT)
    params = init_params(0, dtype=D)
    for x, y in data.fixed_batches(train):
        x = x.to(D)
        assert all_ok(compare(anchor_grad(params, x, y), bp.grad(params, x, y)))