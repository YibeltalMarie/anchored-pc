"""Step 6b-2 checks: training several seeds at once gives the same runs as one at a time."""

import pytest
import torch

from apc import bp, data
from apc.anchor import anchor_grad
from apc.batched import (run_many_batched, seed_clip, seed_evaluate, seed_norm, stack,
                         train_batched, unstack)
from apc.model import energy_activity_grad, energy_weight_grad, feedforward_state, init_params
from apc.train import RunConfig, load_run, train

SIZES = (20, 16, 12, 5)
D = torch.float64
SEEDS = [0, 1, 2]


def splits(n=640, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, SIZES[0], generator=gen, dtype=D)
    teacher = torch.randn(SIZES[0], SIZES[-1], generator=gen, dtype=D)
    y = (x @ teacher).argmax(dim=1)
    idx = torch.arange(n)
    return data.Split(x[:512], y[:512], idx[:512]), data.Split(x[512:], y[512:], idx[512:])


def cfg(**kw):
    base = dict(method="bp", alpha=0.5, seed=0, sizes=SIZES, n_updates=20, batch_size=32,
                T_pc=20, check_every=5, eval_every=10)
    base.update(kw)
    return RunConfig(**base)


def close(a, b, rtol=1e-9, atol=1e-12):
    return all(torch.allclose(p, q, rtol=rtol, atol=atol) for pa, pb in zip(a, b) for p, q in zip(pa, pb))


def stacked_inputs():
    params = stack([init_params(s, sizes=SIZES, dtype=D) for s in SEEDS])
    gen = torch.Generator().manual_seed(5)
    x = torch.rand(len(SEEDS), 8, SIZES[0], generator=gen, dtype=D)
    y = torch.randint(0, SIZES[-1], (len(SEEDS), 8), generator=gen)
    return params, x, y


def test_stack_and_unstack_round_trip():
    singles = [init_params(s, sizes=SIZES, dtype=D) for s in SEEDS]
    params = stack(singles)
    for s, single in enumerate(singles):
        assert close(unstack(params, s), single, rtol=0, atol=0)


def test_gradient_functions_work_per_seed_with_a_seed_dimension():
    params, x, y = stacked_inputs()
    hidden = [z + 0.2 for z in feedforward_state(params, x)]
    dz = energy_activity_grad(params, x, hidden, y, 1.0)
    gw = energy_weight_grad(params, x, hidden, y, 1.0)
    ga = anchor_grad(params, x, y)
    for s in range(len(SEEDS)):
        p, hs = unstack(params, s), [h[s] for h in hidden]
        assert all(torch.allclose(a[s], b, rtol=1e-12, atol=1e-15)
                   for a, b in zip(dz, energy_activity_grad(p, x[s], hs, y[s], 1.0)))
        assert close(unstack(gw, s), energy_weight_grad(p, x[s], hs, y[s], 1.0), rtol=1e-12, atol=1e-15)
        assert close(unstack(ga, s), bp.grad(p, x[s], y[s]), rtol=1e-10, atol=1e-13)


def test_clipping_is_per_seed():
    params, x, y = stacked_inputs()
    g = anchor_grad(params, x, y)
    big = [(W * torch.tensor([10.0, 1.0, 1.0], dtype=D).view(-1, 1, 1),
            b * torch.tensor([10.0, 1.0, 1.0], dtype=D).view(-1, 1)) for W, b in g]
    n = seed_norm([t for pair in big for t in pair])
    c = float((n[0] + n[1:].max()) / 2)
    clipped, before, mask = seed_clip(big, c)
    after = seed_norm([t for pair in clipped for t in pair])
    assert mask.tolist() == [True, False, False]
    assert after[0].item() == pytest.approx(c, rel=1e-12)
    assert torch.allclose(after[1:], before[1:], rtol=1e-14)


def test_evaluation_matches_one_seed_at_a_time():
    tr, va = splits()
    params = stack([init_params(s, sizes=SIZES, dtype=D) for s in SEEDS])
    for s, ev in enumerate(seed_evaluate(params, va.x, va.y)):
        single = bp.evaluate(unstack(params, s), va.x, va.y)
        assert ev["cross_entropy"] == pytest.approx(single["cross_entropy"], rel=1e-12)
        assert ev["accuracy"] == single["accuracy"]


@pytest.mark.parametrize("kw", [
    dict(method="bp"),
    dict(method="pc"),
    dict(method="nudge", lam=0.1, T_lam=20),
    dict(method="blend", beta=0.5),
    dict(method="nm_bp", beta=0.5, clip_c=0.05),
    dict(method="blend", beta=0.25, clip_c=0.05),
])
def test_batched_runs_equal_single_runs(kw):
    tr, va = splits()
    cfgs = [cfg(seed=s, **kw) for s in SEEDS]
    for (rb, log_b, p_b), c in zip(train_batched(cfgs, tr, va), cfgs):
        rs, log_s, p_s = train(c, tr, va)
        assert close(p_b, p_s)
        assert rb["status"] == rs["status"] and len(log_b) == len(log_s)
        assert rb["final"]["cross_entropy"] == pytest.approx(rs["final"]["cross_entropy"], rel=1e-9)
        assert rb["convergence_checks"] == rs["convergence_checks"]
        assert rb["clipped_fraction"] == rs["clipped_fraction"]
        assert rb["batched_with"] == SEEDS


def test_a_failing_seed_does_not_affect_the_others():
    tr, va = splits()
    x = tr.x.clone()
    x[7] = float("nan")  # one bad image; each seed reaches it at its own update
    bad = data.Split(x, tr.y, tr.idx)
    cfgs = [cfg(seed=s) for s in SEEDS]
    for (rb, log_b, _), c in zip(train_batched(cfgs, bad, va), cfgs):
        rs, log_s, _ = train(c, bad, va)
        assert rb["status"] == rs["status"] == "numerical_failure"
        assert rb["failed_at_update"] == rs["failed_at_update"]
        assert [r["update"] for r in log_b] == [r["update"] for r in log_s]


def test_only_seeds_may_differ_and_each_seed_appears_once():
    tr, va = splits()
    with pytest.raises(ValueError):
        train_batched([cfg(seed=0), cfg(seed=1, alpha=0.3)], tr, va)
    with pytest.raises(ValueError):
        train_batched([cfg(seed=0), cfg(seed=0)], tr, va)


def test_run_many_batched_resumes_and_groups(tmp_path):
    tr, va = splits()
    first = run_many_batched([cfg(seed=0), cfg(seed=1)], tr, va, tmp_path, {})
    assert [r["resumed"] for r in first] == [False, False]
    mixed = [cfg(seed=0), cfg(seed=1), cfg(seed=2), cfg(method="pc", seed=0)]
    second = run_many_batched(mixed, tr, va, tmp_path, {})
    assert [r["resumed"] for r in second] == [True, True, False, False]
    assert load_run(tmp_path, "bp_lr0.5_seed2")["batched_with"] == [2]
    assert [r["name"] for r in second] == [c.name for c in mixed]




def test_batched_nudge_diagnostic_equals_the_single_run():
    tr, va = splits()
    cfgs = [cfg(seed=s, method="blend", beta=0.5, nudge_diag=True, T_lam=20) for s in SEEDS]
    for (_, log_b, _), c in zip(train_batched(cfgs, tr, va), cfgs):
        _, log_s, _ = train(c, tr, va)
        pairs = [(a, b) for a, b in zip(log_b, log_s) if "nudge_cos" in b]
        assert pairs and all("nudge_cos" in a for a, _ in pairs)
        for a, b in pairs:
            for k in ("nudge_cos", "nudge_norm_ratio", "nudge_gap"):
                assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12)