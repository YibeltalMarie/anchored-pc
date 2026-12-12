"""The exploratory follow ups of spec Section 20.2, registered before running.

A. BP with a linear or cosine learning rate decay.
B. Per layer norm matched BP, run only if the layers are clearly imbalanced.

Learning rates are chosen on seeds 0 to 9 and results are reported on seeds
10 to 19, on validation data only: the test set was already used once.
Comparisons are paired by seed with the existing confirmation runs.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import torch

from apc import data
from apc.batched import run_many_batched
from apc.blend import blend_parts
from apc.confirm import CONFIRM_SEEDS
from apc.diagnostics import norm
from apc.stage_b import TUNING_SEEDS, make_config, summarize_method, tune, key_of
from apc.stats import holm, paired_t_two_sided
from apc.train import load_run

IMBALANCE_FACTOR = 1.5


def layer_imbalance(param_sets: list, batches: list, T_pc: int, eta: float = 0.1) -> dict:
    """Mean ratio |g_PC,l| / |g_A,l| for each layer, over every weight set and batch,
    and whether the largest exceeds the smallest by more than IMBALANCE_FACTOR."""
    ratios: list[list[float]] = []
    for params in param_sets:
        for x, y in batches:
            g_a, g_pc = blend_parts(params, x, y, T_pc, eta)
            ratios.append([norm([lp]) / max(norm([la]), 1e-12) for la, lp in zip(g_a, g_pc)])
    mean = [statistics.mean(r[l] for r in ratios) for l in range(len(ratios[0]))]
    factor = max(mean) / min(mean)
    return {"ratio_by_layer": mean, "factor": factor, "run_b": factor > IMBALANCE_FACTOR}


def h1_blend_weights(selection: dict, locked: dict, confirm_dir: str | Path, device: torch.device,
                     seeds=CONFIRM_SEEDS) -> list:
    """The saved final weights of the H1 blend runs, one set per evaluation seed."""
    p = selection["h1"]["blend"]
    out = []
    for s in seeds:
        path = Path(confirm_dir) / make_config(p["key"], p["lr"], s, locked).name / "params.pt"
        out.append([(W.to(device), b.to(device)) for W, b in torch.load(path)])
    return out


def tune_followup(keys: tuple[str, ...], locked: dict, train_split: data.Split, val_split: data.Split,
                  out_dir: str | Path, environment: dict, seeds=TUNING_SEEDS, **overrides) -> dict:
    """The Stage B sweep for the follow up methods on the tuning seeds.

    Returns {key: summary} with each key's best rate and mean validation CE.
    """
    results = tune(locked, train_split, val_split, out_dir, environment, seeds=seeds, keys=keys, **overrides)
    grouped: dict[str, dict[float, list[dict]]] = {}
    for r in results:
        grouped.setdefault(key_of(r["config"]), {}).setdefault(r["config"]["alpha"], []).append(r)
    return {k: summarize_method(v) for k, v in grouped.items()}


def best_schedule(summary: dict) -> tuple[str, float]:
    """The schedule and starting rate with the lowest mean validation CE (follow up A)."""
    key = min(("bp_linear", "bp_cosine"), key=lambda k: summary[k]["best_mean_ce"])
    return key, summary[key]["best_lr"]


def evaluate_followup(key: str, lr: float, locked: dict, train_split: data.Split, val_split: data.Split,
                      out_dir: str | Path, environment: dict, seeds=CONFIRM_SEEDS, **overrides) -> list[float]:
    """Validation CE of one follow up method at its chosen rate, on each evaluation seed."""
    cfgs = [make_config(key, lr, s, locked, **overrides) for s in seeds]
    res = run_many_batched(cfgs, train_split, val_split, out_dir, environment)
    return [r["final"]["cross_entropy"] if r["final"] else float("inf") for r in res]


def reference_ce(selection: dict, locked: dict, confirm_dir: str | Path, role: str,
                 seeds=CONFIRM_SEEDS, **overrides) -> list[float]:
    """Validation CE of a locked H1 configuration from the confirmation runs."""
    p = selection["h1"][role]
    out = []
    for s in seeds:
        r = load_run(confirm_dir, make_config(p["key"], p["lr"], s, locked, **overrides).name)
        out.append(r["final"]["cross_entropy"] if r["final"] else float("inf"))
    return out


def compare(followup: dict[str, list[float]], reference: dict[str, list[float]],
            pairs: list[tuple[str, str]]) -> dict:
    """Two sided paired t tests, follow up minus reference, Holm corrected together."""
    tests = {f"{f} vs {r}": paired_t_two_sided([a - b for a, b in zip(followup[f], reference[r])])
             for f, r in pairs}
    corrected = holm({name: t["p"] for name, t in tests.items()})
    for name, t in tests.items():
        t.update(corrected[name])
    return tests