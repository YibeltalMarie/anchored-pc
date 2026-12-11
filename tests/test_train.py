"""Step 6a checks: the training loop, logging, end states and resume.

A small synthetic task keeps these fast: 20 inputs, 5 classes, labels that a
network can learn.
"""

import math

import pytest
import torch

from apc import bp, data
from apc.diagnostics import norm
from apc.model import init_params
from apc.train import RunConfig, classify, compute_update, run_and_save, train

SIZES = (20, 16, 12, 5)
D = torch.float64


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


def same(a, b):
    return all(torch.equal(p, q) for pa, pb in zip(a, b) for p, q in zip(pa, pb))


def test_bp_run_learns_and_ends_stable():
    tr, va = splits()
    result, log, _ = train(cfg(n_updates=60), tr, va)
    start = bp.evaluate(init_params(0, sizes=SIZES, dtype=D), va.x, va.y)["cross_entropy"]
    assert result["status"] == "stable"
    assert result["final"]["cross_entropy"] < start
    assert len(log) == 60 and [c["update"] for c in result["curve"]] == [10, 20, 30, 40, 50, 60]


def test_same_config_gives_identical_runs():
    tr, va = splits()
    r1, log1, p1 = train(cfg(method="pc"), tr, va)
    r2, log2, p2 = train(cfg(method="pc"), tr, va)
    assert same(p1, p2) and log1 == log2 and r1["final"] == r2["final"]


def test_bp_loop_matches_plain_sgd_without_clipping():
    tr, va = splits()
    _, _, p_loop = train(cfg(), tr, va)
    stream = data.BatchStream(tr, 32, seed=0)
    p_sgd = bp.sgd(init_params(0, sizes=SIZES, dtype=D), stream, alpha=0.5, n_updates=20)
    assert same(p_loop, p_sgd)


def test_blend_at_beta_one_and_nudge_at_lambda_one_update_like_standard_pc():
    tr, _ = splits()
    params = init_params(0, sizes=SIZES, dtype=D)
    x, y = tr.x[:32], tr.y[:32]
    g_pc, _ = compute_update(cfg(method="pc"), params, x, y)
    g_blend, _ = compute_update(cfg(method="blend", beta=1.0), params, x, y)
    g_nudge, _ = compute_update(cfg(method="nudge", lam=1.0, T_lam=20), params, x, y)
    assert same(g_pc, g_blend) and same(g_pc, g_nudge)


def test_clipping_and_norm_matched_bp_inside_an_update():
    tr, _ = splits()
    params = init_params(0, sizes=SIZES, dtype=D)
    x, y = tr.x[:32], tr.y[:32]
    g_free, _ = compute_update(cfg(method="blend", beta=0.5), params, x, y)
    c = norm(g_free) / 2
    g_clip, info = compute_update(cfg(method="blend", beta=0.5, clip_c=c), params, x, y)
    g_nm, info_nm = compute_update(cfg(method="nm_bp", beta=0.5, clip_c=c), params, x, y)
    assert info["clipped"] and norm(g_clip) == pytest.approx(c, rel=1e-12)
    assert norm(g_nm) == pytest.approx(c, rel=1e-12) and not info_nm["skipped"]


def test_convergence_is_checked_on_schedule_for_pc_methods_only():
    tr, va = splits()
    _, log_pc, _ = train(cfg(method="pc"), tr, va)
    _, log_bp, _ = train(cfg(), tr, va)
    assert [r["update"] for r in log_pc if "converged" in r] == [1, 5, 10, 15, 20]
    assert not any("converged" in r for r in log_bp)


def test_a_nan_in_the_data_stops_the_run_as_a_numerical_failure():
    tr, va = splits()
    bad = data.Split(torch.full_like(tr.x, float("nan")), tr.y, tr.idx)
    result, log, _ = train(cfg(), bad, va)
    assert result["status"] == "numerical_failure"
    assert result["failed_at_update"] == 1 and len(log) == 1 and result["final"] is None


@pytest.mark.parametrize("failed, ce, expected", [
    (True, 0.3, "numerical_failure"),
    (False, None, "numerical_failure"),
    (False, float("nan"), "numerical_failure"),
    (False, math.log(10), "learning_failure"),
    (False, 2.4, "learning_failure"),
    (False, 0.3, "stable"),
])
def test_classify_end_states(failed, ce, expected):
    assert classify(failed, ce, 10) == expected


def test_finished_runs_are_skipped_and_unfinished_runs_are_redone(tmp_path):
    tr, va = splits()
    c = cfg()
    first = run_and_save(c, tr, va, tmp_path, {"note": "test"})
    result_file = tmp_path / c.name / "result.json"
    stamp = result_file.stat().st_mtime_ns
    again = run_and_save(c, tr, va, tmp_path, {"note": "test"})
    assert not first["resumed"] and again["resumed"]
    assert result_file.stat().st_mtime_ns == stamp
    result_file.unlink()
    redone = run_and_save(c, tr, va, tmp_path, {"note": "test"})
    assert not redone["resumed"] and result_file.exists()


def test_config_names_and_validation():
    assert cfg(method="blend", beta=0.25, alpha=0.6, seed=3).name == "blend_beta0.25_lr0.6_seed3"
    assert cfg(method="nudge", lam=0.01, T_lam=20).name == "nudge_lam0.01_lr0.5_seed0"
    for bad in (dict(method="blend"), dict(method="nudge", lam=0.1),
                dict(method="bp", beta=0.5), dict(method="sgd")):
        with pytest.raises(ValueError):
            cfg(**bad)


def test_a_config_for_another_activation_is_refused():
    tr, va = splits()
    with pytest.raises(RuntimeError):
        train(cfg(activation="relu"), tr, va)



def test_blend_runs_can_log_the_comparison_with_weak_nudge():
    tr, va = splits()
    _, log, _ = train(cfg(method="blend", beta=0.5, nudge_diag=True, T_lam=20), tr, va)
    logged = [r for r in log if "nudge_cos" in r]
    assert [r["update"] for r in logged] == [r["update"] for r in log if "converged" in r]
    assert all(-1.0 <= r["nudge_cos"] <= 1.0 + 1e-12 and r["nudge_gap"] >= 0 for r in logged)


def test_nudge_diagnostic_is_refused_outside_blend_runs():
    for bad in (dict(method="nm_bp", beta=0.5, nudge_diag=True, T_lam=20),
                dict(method="blend", beta=0.5, nudge_diag=True),
                dict(method="blend", beta=0.0, nudge_diag=True, T_lam=20)):
        with pytest.raises(ValueError):
            cfg(**bad)