"""Stage B tuning: the learning rate sweep and the H1 and H2 selections (spec Sections 13 to 15).

Every method runs at learning rates 0.3, 0.6, 1.2, ... with seeds 0 to 9 on
validation data. A method stops once all its seeds fail at one rate, since a
higher rate can no longer change its largest stable rate (Section 14), and the
sweep ends when every method has stopped. Blend runs also log the Section 15
comparison with weak nudge at lam = beta.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

from apc import data
from apc.batched import run_many_batched
from apc.train import RunConfig

START_LR = 0.3
MAX_LEVELS = 12
TUNING_SEEDS = tuple(range(10))
BETAS = (0.1, 0.25, 0.5, 0.75)
COMPARATOR_LAMBDAS = (0.01, 0.1)
PATH_LAMBDAS = (0.25, 0.5, 0.75)

# key -> RunConfig fields. Weak nudge at 0.25, 0.5 and 0.75 is the nudge path
# of Section 15; 0.1 serves as both comparator and path point.
SPECS = {"bp": dict(method="bp"), "pc": dict(method="pc")}
SPECS.update({f"nudge{l:g}": dict(method="nudge", lam=l) for l in COMPARATOR_LAMBDAS + PATH_LAMBDAS})
SPECS.update({f"blend{b:g}": dict(method="blend", beta=b, nudge_diag=True) for b in BETAS})
SPECS.update({f"nm{b:g}": dict(method="nm_bp", beta=b) for b in BETAS})

# Exploratory follow ups (Section 20.2), kept apart so the Stage B sweep is unchanged.
FOLLOWUP_SPECS = {
    "bp_linear": dict(method="bp", schedule="linear"),
    "bp_cosine": dict(method="bp", schedule="cosine"),
    "nml0.75": dict(method="nm_layer", beta=0.75),
}
ALL_SPECS = {**SPECS, **FOLLOWUP_SPECS}

def learning_rate(level: int, start: float = START_LR) -> float:
    return start * 2 ** level


def make_config(key: str, alpha: float, seed: int, locked: dict, **overrides) -> RunConfig:
    spec = dict(ALL_SPECS[key])
    common = {k: locked[k] for k in ("activation", "eta", "T_pc", "batch_size", "clip_c")}
    if spec["method"] == "nudge":
        spec["T_lam"] = locked["T_nudge"][spec["lam"]]
    if spec.get("nudge_diag"):
        spec["T_lam"] = locked["T_nudge"][spec["beta"]]
    return RunConfig(alpha=alpha, seed=seed, **common, **spec, **overrides)


def key_of(config: dict) -> str:
    """The SPECS key a saved run belongs to."""
    m = config["method"]
    if m == "bp":
        schedule = config.get("schedule", "constant")
        return "bp" if schedule == "constant" else f"bp_{schedule}"
    if m == "pc":
        return m
    if m == "nm_layer":
        return f"nml{config['beta']:g}"
    if m == "nudge":
        return f"nudge{config['lam']:g}"
    return f"{'blend' if m == 'blend' else 'nm'}{config['beta']:g}"


def tune(locked: dict, train_split: data.Split, val_split: data.Split, out_dir: str | Path,
         environment: dict, seeds: tuple[int, ...] = TUNING_SEEDS, keys: tuple[str, ...] | None = None,
         start: float = START_LR, max_levels: int = MAX_LEVELS, save_params: bool = False,
         **overrides) -> list[dict]:
    """Run the sweep level by level and return every result."""
    alive = list(keys or SPECS)
    results: list[dict] = []
    for level in range(max_levels):
        if not alive:
            break
        alpha = learning_rate(level, start)
        print(f"\n=== learning rate {alpha:g}: {len(alive)} methods still running ===")
        cfgs = [make_config(k, alpha, s, locked, **overrides) for k in alive for s in seeds]
        level_results = run_many_batched(cfgs, train_split, val_split, out_dir, environment,
                                         save_params=save_params)
        results += level_results
        stable = {key_of(r["config"]) for r in level_results if r["status"] == "stable"}
        stopped = [k for k in alive if k not in stable]
        if stopped:
            print("every seed failed, stopping:", ", ".join(stopped))
        alive = [k for k in alive if k in stable]
    if alive:
        print(f"warning: still stable after {max_levels} levels:", ", ".join(alive))
    return results


def _by_key(results: list[dict]) -> dict[str, dict[float, list[dict]]]:
    out: dict[str, dict[float, list[dict]]] = {}
    for r in results:
        out.setdefault(key_of(r["config"]), {}).setdefault(r["config"]["alpha"], []).append(r)
    return out


def _ce(r: dict) -> float:
    return r["final"]["cross_entropy"] if r["final"] else math.inf


def largest_stable(runs: list[dict]) -> tuple[float | None, int]:
    """For one method and seed: the largest rate at which that run and every run
    at a smaller rate are stable, and how many grid steps that is (0 if none)."""
    best, steps = None, 0
    for r in sorted(runs, key=lambda r: r["config"]["alpha"]):
        if r["status"] != "stable":
            break
        best, steps = r["config"]["alpha"], steps + 1
    return best, steps


def summarize_method(by_alpha: dict[float, list[dict]]) -> dict:
    """Mean validation CE at each rate, the best rate, and each seed's largest stable rate."""
    mean_ce = {a: statistics.mean(_ce(r) for r in rs) for a, rs in sorted(by_alpha.items())}
    best = min(mean_ce, key=mean_ce.get)
    per_seed: dict[int, list[dict]] = {}
    for rs in by_alpha.values():
        for r in rs:
            per_seed.setdefault(r["config"]["seed"], []).append(r)
    stable = {s: largest_stable(rs) for s, rs in sorted(per_seed.items())}
    return {
        "mean_ce_by_lr": mean_ce,
        "best_lr": best,
        "best_mean_ce": mean_ce[best],
        "largest_stable_by_seed": {s: v[0] for s, v in stable.items()},
        "stable_steps_by_seed": {s: v[1] for s, v in stable.items()},
        "mean_stable_steps": statistics.mean(v[1] for v in stable.values()),
    }


def select(results: list[dict]) -> dict:
    """The H1 and H2 selections of Section 13.1. Ties go to the smaller beta or lambda."""
    methods = {k: summarize_method(v) for k, v in _by_key(results).items()}

    def best_of(keys, score, values):
        return min(zip(keys, values), key=lambda kv: (score(kv[0]), kv[1]))

    blend_keys = [f"blend{b:g}" for b in BETAS if f"blend{b:g}" in methods]
    nudge_keys = [f"nudge{l:g}" for l in COMPARATOR_LAMBDAS if f"nudge{l:g}" in methods]
    betas = [float(k[5:]) for k in blend_keys]
    lams = [float(k[5:]) for k in nudge_keys]

    h1_blend, h1_beta = best_of(blend_keys, lambda k: methods[k]["best_mean_ce"], betas)
    h1_nudge, h1_lam = best_of(nudge_keys, lambda k: methods[k]["best_mean_ce"], lams)
    h2_blend, h2_beta = best_of(blend_keys, lambda k: -methods[k]["mean_stable_steps"], betas)
    h2_nudge, h2_lam = best_of(nudge_keys, lambda k: -methods[k]["mean_stable_steps"], lams)

    def pick(key):
        return {"key": key, "lr": methods[key]["best_lr"], "mean_ce": methods[key]["best_mean_ce"]}

    h1 = {"blend": pick(h1_blend), "bp": pick("bp"), "pc": pick("pc"),
          "nudge": pick(h1_nudge), "nm": pick(f"nm{h1_beta:g}")}
    h2 = {"blend": h2_blend, "bp": "bp", "pc": "pc", "nudge": h2_nudge, "nm": f"nm{h2_beta:g}"}
    return {"methods": methods, "h1": h1, "h1_beta": h1_beta, "h1_lambda": h1_lam,
            "h2": h2, "h2_beta": h2_beta, "h2_lambda": h2_lam}


def selection_yaml(sel: dict) -> str:
    """The text of configs/selection.yaml, locked before confirmation (Section 13.3)."""
    lines = ["# Locked by the Stage B tuning phase, seeds 0 to 9, validation data (Section 13.1).",
             "# Evidence: runs/stage_b_tuning/selection.json in Google Drive.",
             "h1:"]
    for role, p in sel["h1"].items():
        lines.append(f"  {role}: {{key: {p['key']}, lr: {p['lr']!r}}}")
    lines.append("h2:")
    for role, key in sel["h2"].items():
        lines.append(f"  {role}: {key}")
    return "\n".join(lines) + "\n"