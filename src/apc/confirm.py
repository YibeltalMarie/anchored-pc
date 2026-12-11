"""Stage B confirmation, the single test evaluation and the verdict (spec Sections 13 and 14).

1. The locked H1 configurations run on seeds 10 to 19, saving their weights.
2. The H2 configurations run the full learning rate sweep on the same seeds,
   until every method fails on every confirmation seed.
3. The test set is evaluated once, on the H1 runs. A second call loads the
   saved result and never touches the test set again.
4. The statistics of Section 13 give the verdict.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from apc import bp, data
from apc.batched import run_many_batched
from apc.config import CONFIG_DIR, load_yaml
from apc.stage_b import MAX_LEVELS, key_of, largest_stable, make_config, tune
from apc.stats import COMPARATORS, verdict
from apc.train import RunConfig

CONFIRM_SEEDS = tuple(range(10, 20))


def load_selection(config_dir: Path = CONFIG_DIR) -> dict:
    return load_yaml("selection.yaml", config_dir)


def h1_configs(selection: dict, locked: dict, seeds: tuple[int, ...] = CONFIRM_SEEDS,
               **overrides) -> list[RunConfig]:
    return [make_config(p["key"], p["lr"], s, locked, **overrides)
            for p in selection["h1"].values() for s in seeds]


def run_confirmation(selection: dict, locked: dict, train_split: data.Split, val_split: data.Split,
                     out_dir: str | Path, environment: dict, seeds: tuple[int, ...] = CONFIRM_SEEDS,
                     max_levels: int = MAX_LEVELS, **overrides) -> tuple[list[dict], list[dict]]:
    """Steps 1 and 2. Returns (H1 results, H2 sweep results)."""
    print("=== H1: locked configurations ===")
    h1 = run_many_batched(h1_configs(selection, locked, seeds, **overrides), train_split, val_split,
                          out_dir, environment, save_params=True)
    keys = tuple(dict.fromkeys(selection["h2"].values()))
    print("\n=== H2: learning rate sweep ===")
    h2 = tune(locked, train_split, val_split, out_dir, environment, seeds=seeds, keys=keys,
              max_levels=max_levels, save_params=True, **overrides)
    return h1, h2


def evaluate_test(selection: dict, locked: dict, out_dir: str | Path, data_root: str | Path | None,
                  device: str | torch.device = "cpu", seeds: tuple[int, ...] = CONFIRM_SEEDS,
                  test_split: data.Split | None = None, **overrides) -> dict:
    """Step 3: the single evaluation of the H1 runs on the test set (Section 13.3)."""
    path = Path(out_dir) / "test_results.json"
    if path.exists():
        print("The test set was already evaluated; loading the saved result.")
        return json.loads(path.read_text())["results"]
    if test_split is None:
        test_split = data.load_test(data_root, device, confirm_final_evaluation=True)
    results = {}
    for cfg in h1_configs(selection, locked, seeds, **overrides):
        params = torch.load(Path(out_dir) / cfg.name / "params.pt", map_location=test_split.x.device)
        results[cfg.name] = bp.evaluate(params, test_split.x, test_split.y)
    path.write_text(json.dumps({"selection": selection, "results": results}, indent=2))
    return results


def analyze(selection: dict, locked: dict, h1_results: list[dict], h2_results: list[dict],
            test_results: dict, seeds: tuple[int, ...] = CONFIRM_SEEDS, **overrides) -> dict:
    """Step 4: per seed differences, blend minus each comparator, and the verdict."""
    roles = list(selection["h1"])
    val = {r["name"]: r["final"]["cross_entropy"] if r["final"] else float("inf") for r in h1_results}
    test_ce, val_ce = {}, {}
    for role in roles:
        cfgs = [make_config(selection["h1"][role]["key"], selection["h1"][role]["lr"], s, locked, **overrides)
                for s in seeds]
        test_ce[role] = [test_results[c.name]["cross_entropy"] for c in cfgs]
        val_ce[role] = [val[c.name] for c in cfgs]
    by_key: dict[str, dict[int, list[dict]]] = {}
    for r in h2_results:
        by_key.setdefault(key_of(r["config"]), {}).setdefault(r["config"]["seed"], []).append(r)
    steps = {role: [largest_stable(by_key[selection["h2"][role]][s])[1] for s in seeds]
             for role in selection["h2"]}
    h1_diffs = {c: [a - b for a, b in zip(test_ce["blend"], test_ce[c])] for c in COMPARATORS}
    h2_diffs = {c: [a - b for a, b in zip(steps["blend"], steps[c])] for c in COMPARATORS}
    return {
        "test_ce": test_ce,
        "val_ce": val_ce,
        "stable_steps": steps,
        "summary": {role: {"test_ce_mean": statistics.mean(test_ce[role]),
                           "test_ce_sd": statistics.stdev(test_ce[role]) if len(seeds) > 1 else 0.0,
                           "val_ce_mean": statistics.mean(val_ce[role]),
                           "mean_stable_steps": statistics.mean(steps[role])} for role in roles},
        "verdict": verdict(h1_diffs, h2_diffs),
    }