"""Step 9a checks: the Stage B sweep, largest stable rates and the H1 and H2 selections."""

import torch
import yaml

from apc import data
from apc.stage_b import SPECS, key_of, largest_stable, make_config, select, selection_yaml, tune

SIZES = (20, 16, 12, 5)
LOCKED = {"activation": "tanh", "eta": 0.1, "T_pc": 5, "batch_size": 32, "clip_c": None,
          "T_nudge": {0.01: 5, 0.1: 5, 0.25: 5, 0.5: 5, 0.75: 5, 1.0: 5}}


def splits(n=640):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(n, SIZES[0], generator=gen, dtype=torch.float64)
    y = (x @ torch.randn(SIZES[0], SIZES[-1], generator=gen, dtype=torch.float64)).argmax(dim=1)
    idx = torch.arange(n)
    return data.Split(x[:512], y[:512], idx[:512]), data.Split(x[512:], y[512:], idx[512:])


def test_specs_cover_every_method_and_map_back_to_their_keys():
    assert len(SPECS) == 15
    for key in SPECS:
        cfg = make_config(key, 0.3, 0, LOCKED)
        assert key_of(vars(cfg)) == key
        if cfg.method == "blend":
            assert cfg.nudge_diag and cfg.T_lam == 5


def run(alpha, seed, status, ce=0.3, method="bp", beta=None, lam=None):
    return {"config": {"method": method, "beta": beta, "lam": lam, "alpha": alpha, "seed": seed},
            "status": status, "final": {"cross_entropy": ce} if status != "numerical_failure" else None}


def test_largest_stable_stops_at_the_first_failure():
    runs = [run(0.3, 0, "stable"), run(0.6, 0, "stable"), run(1.2, 0, "learning_failure"),
            run(2.4, 0, "stable")]
    assert largest_stable(runs) == (0.6, 2)
    assert largest_stable([run(0.3, 0, "numerical_failure")]) == (None, 0)


def fake_sweep():
    """Two seeds, rates 0.3 and 0.6. blend0.5 has the lowest loss but fails at 0.6,
    blend0.1 has the widest stable range, nudge0.01 and nudge0.1 tie on stability."""
    out = []
    def add(method, ce03, ce06, ok06, **kw):
        for s in (0, 1):
            out.append(run(0.3, s, "stable", ce03, method, **kw))
            out.append(run(0.6, s, "stable", ce06, method, **kw) if ok06 else
                       run(0.6, s, "learning_failure", 2.5, method, **kw))
    add("bp", 0.32, 0.30, True)
    add("pc", 0.34, 0.33, True)
    add("nudge", 0.31, 0.29, True, lam=0.01)
    add("nudge", 0.31, 0.30, True, lam=0.1)
    add("blend", 0.31, 0.305, True, beta=0.1)
    add("blend", 0.30, 0.28, False, beta=0.5)
    add("nm_bp", 0.33, 0.31, True, beta=0.1)
    add("nm_bp", 0.34, 0.32, True, beta=0.5)
    return out


def test_h1_selects_by_loss_and_h2_by_stability():
    sel = select(fake_sweep())
    assert sel["h1"]["blend"] == {"key": "blend0.5", "lr": 0.3, "mean_ce": 0.30}
    assert sel["h1"]["nm"]["key"] == "nm0.5"           # norm matched BP uses the H1 beta
    assert sel["h1"]["bp"]["lr"] == 0.6
    assert sel["h1"]["nudge"]["key"] == "nudge0.01"     # 0.29 beats 0.30
    assert sel["h2"]["blend"] == "blend0.1"            # blend0.5 fails at 0.6
    assert sel["h2"]["nm"] == "nm0.1"                  # norm matched BP uses the H2 beta
    assert sel["h2"]["nudge"] == "nudge0.01"           # tie on stability goes to the smaller lambda
    assert sel["methods"]["blend0.5"]["best_mean_ce"] == 0.30


def test_selection_yaml_parses_and_names_every_role():
    cfg = yaml.safe_load(selection_yaml(select(fake_sweep())))
    assert set(cfg["h1"]) == set(cfg["h2"]) == {"blend", "bp", "pc", "nudge", "nm"}
    assert cfg["h1"]["blend"] == {"key": "blend0.5", "lr": 0.3}


def test_tune_runs_every_level_while_methods_stay_stable(tmp_path):
    tr, va = splits()
    keys = ("bp", "blend0.5", "nm0.5")
    results = tune(LOCKED, tr, va, tmp_path, {}, seeds=(0, 1), keys=keys, start=0.5, max_levels=2,
                   sizes=SIZES, n_updates=40, check_every=10, eval_every=10)
    assert len(results) == len(keys) * 2 * 2
    assert {r["config"]["alpha"] for r in results} == {0.5, 1.0}


def test_tune_stops_a_method_once_every_seed_fails(tmp_path):
    tr, va = splits()
    results = tune(LOCKED, tr, va, tmp_path, {}, seeds=(0, 1), keys=("bp",), start=1e4, max_levels=3,
                   sizes=SIZES, n_updates=10, eval_every=5)
    assert len(results) == 2 and all(r["status"] != "stable" for r in results)