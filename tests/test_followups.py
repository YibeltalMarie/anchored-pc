"""Checks for the exploratory follow ups of spec Section 20.2."""

import math

import pytest
import torch

from apc import bp, data
from apc.batched import run_many_batched, train_batched
from apc.blend import blend_parts, clip, mix, norm_matched_layer_from_parts
from apc.diagnostics import cosine, norm
from apc.followups import (best_schedule, compare, evaluate_followup, h1_blend_weights, layer_imbalance,
                           reference_ce, tune_followup)
from apc.model import init_params
from apc.stage_b import ALL_SPECS, SPECS, key_of, make_config
from apc.stats import paired_t_two_sided
from apc.train import RunConfig, lr_at, train

SIZES = (20, 16, 12, 5)
D = torch.float64
LOCKED = {"activation": "tanh", "eta": 0.1, "T_pc": 5, "batch_size": 32, "clip_c": None,
          "T_nudge": {0.01: 5, 0.1: 5, 0.25: 5, 0.5: 5, 0.75: 5, 1.0: 5}}
SMALL = dict(sizes=SIZES, n_updates=20, check_every=10, eval_every=10)


def splits(n=640):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(n, SIZES[0], generator=gen, dtype=D)
    y = (x @ torch.randn(SIZES[0], SIZES[-1], generator=gen, dtype=D)).argmax(dim=1)
    idx = torch.arange(n)
    return data.Split(x[:512], y[:512], idx[:512]), data.Split(x[512:], y[512:], idx[512:])


def cfg(**kw):
    base = dict(method="bp", alpha=0.5, seed=0, sizes=SIZES, n_updates=20, batch_size=32,
                T_pc=5, check_every=5, eval_every=10)
    base.update(kw)
    return RunConfig(**base)


def same(a, b):
    return all(torch.equal(p, q) for pa, pb in zip(a, b) for p, q in zip(pa, pb))


def close(a, b, rtol=1e-9, atol=1e-12):
    return all(torch.allclose(p, q, rtol=rtol, atol=atol) for pa, pb in zip(a, b) for p, q in zip(pa, pb))


# A: learning rate schedules

def test_schedules_follow_their_formulas():
    lin, cos_ = cfg(schedule="linear", n_updates=200, alpha=2.0), cfg(schedule="cosine", n_updates=200, alpha=2.0)
    assert lr_at(lin, 1) == 2.0 and lr_at(lin, 200) == pytest.approx(2.0 / 200)
    assert lr_at(cos_, 1) == 2.0 and lr_at(cos_, 101) == pytest.approx(1.0)
    assert lr_at(cfg(alpha=2.0), 150) == 2.0
    assert all(lr_at(lin, t) > lr_at(lin, t + 1) for t in range(1, 200))


def test_schedule_names_and_validation():
    assert cfg(schedule="linear").name == "bp_linear_lr0.5_seed0"
    assert cfg().name == "bp_lr0.5_seed0"
    assert cfg(method="nm_layer", beta=0.75).name == "nm_layer_beta0.75_lr0.5_seed0"
    for bad in (dict(schedule="step"), dict(method="nm_layer"),
                dict(method="nm_bp", beta=0.5, schedule="cosine")):
        with pytest.raises(ValueError):
            cfg(**bad)


def test_scheduled_training_equals_sgd_with_the_decayed_rates():
    tr, va = splits()
    c = cfg(schedule="cosine")
    _, _, p_loop = train(c, tr, va)
    params = init_params(0, sizes=SIZES, dtype=D)
    stream = data.BatchStream(tr, 32, 0)
    for t in range(1, 21):
        x, y = next(stream)
        g = bp.grad(params, x, y)
        a = lr_at(c, t)
        params = [(W - a * gW, b - a * gb) for (W, b), (gW, gb) in zip(params, g)]
    assert same(p_loop, params)


# B: per layer norm matching

def test_per_layer_matching_gives_each_layer_the_clipped_blend_length_in_the_bp_direction():
    params = init_params(0, sizes=SIZES, dtype=D)
    gen = torch.Generator().manual_seed(1)
    x = torch.rand(16, SIZES[0], generator=gen, dtype=D)
    y = torch.randint(0, SIZES[-1], (16,), generator=gen)
    g_a, g_pc = blend_parts(params, x, y, T_pc=20)
    c = norm(mix(g_a, g_pc, 0.75)) / 2
    g, skipped = norm_matched_layer_from_parts(g_a, g_pc, 0.75, c)
    target = clip(mix(g_a, g_pc, 0.75), c)
    assert not skipped
    for gl, tl, al in zip(g, target, g_a):
        assert norm([gl]) == pytest.approx(norm([tl]), rel=1e-12)
        assert cosine([gl], [al]) == pytest.approx(1.0, abs=1e-12)


def test_per_layer_matching_zeroes_a_layer_with_no_bp_gradient():
    params = init_params(0, sizes=SIZES, dtype=D)
    g = [(torch.ones_like(W), torch.ones_like(b)) for W, b in params]
    g_a = [g[0], (torch.zeros_like(params[1][0]), torch.zeros_like(params[1][1])), g[2]]
    out, skipped = norm_matched_layer_from_parts(g_a, g, 0.5, math.inf)
    assert norm([out[1]]) == 0.0 and not skipped


@pytest.mark.parametrize("kw", [dict(schedule="linear"), dict(schedule="cosine"),
                                dict(method="nm_layer", beta=0.5, clip_c=0.05)])
def test_batched_follow_up_runs_equal_single_runs(kw):
    tr, va = splits()
    cfgs = [cfg(seed=s, **kw) for s in (0, 1, 2)]
    for (rb, _, p_b), c in zip(train_batched(cfgs, tr, va), cfgs):
        rs, _, p_s = train(c, tr, va)
        assert close(p_b, p_s) and rb["status"] == rs["status"]
        assert rb["final"]["cross_entropy"] == pytest.approx(rs["final"]["cross_entropy"], rel=1e-9)


# Wiring and statistics

def test_follow_up_keys_stay_out_of_the_stage_b_sweep():
    assert len(SPECS) == 15 and set(ALL_SPECS) - set(SPECS) == {"bp_linear", "bp_cosine", "nml0.75"}
    for key in ("bp_linear", "bp_cosine", "nml0.75", "bp"):
        assert key_of(vars(make_config(key, 0.3, 0, LOCKED))) == key
    assert key_of({"method": "bp", "beta": None, "lam": None}) == "bp"  # results saved before schedules existed


def test_layer_imbalance_reports_one_ratio_per_layer():
    params = init_params(0, sizes=SIZES, dtype=D)
    gen = torch.Generator().manual_seed(2)
    batches = [(torch.rand(8, SIZES[0], generator=gen, dtype=D), torch.randint(0, SIZES[-1], (8,), generator=gen))
               for _ in range(2)]
    out = layer_imbalance([params], batches, T_pc=20)
    assert len(out["ratio_by_layer"]) == len(SIZES) - 1 and out["factor"] >= 1.0
    assert out["run_b"] == (out["factor"] > 1.5)


def test_two_sided_t_and_holm_over_the_follow_up_family():
    assert paired_t_two_sided([0.01, -0.01, 0.02, -0.02])["p"] == pytest.approx(1.0)
    r = paired_t_two_sided([0.010, 0.012, 0.008, 0.011, 0.009])
    assert r["p"] == pytest.approx(2 * 7.3e-5, rel=0.05) and r["ci95"][0] > 0
    tests = compare({"A": [0.01, 0.012, 0.008, 0.011, 0.009]}, {"x": [0.0] * 5, "y": [0.01] * 5},
                    [("A", "x"), ("A", "y")])
    assert tests["A vs x"]["reject"] and not tests["A vs y"]["reject"]


def test_tune_evaluate_and_reference_end_to_end(tmp_path):
    tr, va = splits()
    summary = tune_followup(("bp_linear", "bp_cosine"), LOCKED, tr, va, tmp_path / "tune", {},
                            seeds=(0, 1), max_levels=2, **SMALL)
    assert set(summary) == {"bp_linear", "bp_cosine"}
    best, lr = best_schedule(summary)
    assert summary[best]["best_mean_ce"] <= min(v["best_mean_ce"] for v in summary.values())
    ce = evaluate_followup(best, lr, LOCKED, tr, va, tmp_path / "eval", {},
                           seeds=(10, 11), **SMALL)
    selection = {"h1": {"bp": {"key": "bp", "lr": 0.3}}}
    run_many_batched([make_config("bp", 0.3, s, LOCKED, **SMALL) for s in (10, 11)], tr, va,
                     tmp_path / "confirm", {})
    ref = reference_ce(selection, LOCKED, tmp_path / "confirm", "bp", seeds=(10, 11), **SMALL)
    assert len(ce) == len(ref) == 2 and all(math.isfinite(v) for v in ce + ref)


def test_h1_blend_weights_reads_the_saved_confirmation_weights(tmp_path):
    tr, va = splits()
    cfgs = [make_config("blend0.75", 0.3, s, LOCKED, **SMALL) for s in (10, 11)]
    run_many_batched(cfgs, tr, va, tmp_path, {}, save_params=True)
    selection = {"h1": {"blend": {"key": "blend0.75", "lr": 0.3}}}
    weights = h1_blend_weights(selection, LOCKED, tmp_path, torch.device("cpu"), seeds=(10, 11))
    assert all(close(w, train(c, tr, va)[2]) for w, c in zip(weights, cfgs))