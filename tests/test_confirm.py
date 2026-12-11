"""Step 9b checks: confirmation runs, the single test evaluation and the analysis."""

import torch

from apc import bp, data
from apc.batched import run_many_batched
from apc.confirm import analyze, evaluate_test, h1_configs, run_confirmation

SIZES = (20, 16, 12, 5)
SEEDS = (10, 11, 12)
LOCKED = {"activation": "tanh", "eta": 0.1, "T_pc": 5, "batch_size": 32, "clip_c": None,
          "T_nudge": {0.01: 5, 0.1: 5, 0.25: 5, 0.5: 5, 0.75: 5, 1.0: 5}}
SELECTION = {
    "h1": {"blend": {"key": "blend0.5", "lr": 0.5}, "bp": {"key": "bp", "lr": 0.5},
           "pc": {"key": "pc", "lr": 0.5}, "nudge": {"key": "nudge0.1", "lr": 0.5},
           "nm": {"key": "nm0.5", "lr": 0.5}},
    "h2": {"blend": "blend0.5", "bp": "bp", "pc": "pc", "nudge": "nudge0.1", "nm": "nm0.5"},
}
OVERRIDES = dict(sizes=SIZES, n_updates=20, check_every=10, eval_every=10)


def splits(n=768):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(n, SIZES[0], generator=gen, dtype=torch.float64)
    y = (x @ torch.randn(SIZES[0], SIZES[-1], generator=gen, dtype=torch.float64)).argmax(dim=1)
    idx = torch.arange(n)
    return (data.Split(x[:512], y[:512], idx[:512]), data.Split(x[512:640], y[512:640], idx[512:640]),
            data.Split(x[640:], y[640:], idx[640:]))


def test_confirmation_test_evaluation_and_analysis(tmp_path):
    tr, va, te = splits()
    h1, h2 = run_confirmation(SELECTION, LOCKED, tr, va, tmp_path, {}, seeds=SEEDS, max_levels=3,
                              **OVERRIDES)
    assert len(h1) == 5 * len(SEEDS)
    for cfg in h1_configs(SELECTION, LOCKED, SEEDS, **OVERRIDES):
        assert (tmp_path / cfg.name / "params.pt").exists()

    test = evaluate_test(SELECTION, LOCKED, tmp_path, None, seeds=SEEDS, test_split=te, **OVERRIDES)
    assert len(test) == 5 * len(SEEDS)
    # A second call must not touch the test set: no split and no data folder are given.
    assert evaluate_test(SELECTION, LOCKED, tmp_path, None, seeds=SEEDS, **OVERRIDES) == test

    out = analyze(SELECTION, LOCKED, h1, h2, test, seeds=SEEDS, **OVERRIDES)
    assert set(out["summary"]) == {"blend", "bp", "pc", "nudge", "nm"}
    assert all(len(v) == len(SEEDS) for v in out["stable_steps"].values())
    assert set(out["verdict"]["tests"]) == {f"H{h} vs {c}" for h in (1, 2)
                                             for c in ("bp", "pc", "nudge", "nm")}


def test_saved_weights_reproduce_the_validation_result(tmp_path):
    tr, va, _ = splits()
    sel = {"h1": {"bp": {"key": "bp", "lr": 0.5}}, "h2": {}}
    cfg = h1_configs(sel, LOCKED, (10,), **OVERRIDES)[0]
    r = run_many_batched([cfg], tr, va, tmp_path, {}, save_params=True)[0]
    params = torch.load(tmp_path / cfg.name / "params.pt")
    assert abs(bp.evaluate(params, va.x, va.y)["cross_entropy"] - r["final"]["cross_entropy"]) < 1e-12