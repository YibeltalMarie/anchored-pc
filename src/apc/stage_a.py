"""Stage A: rerun the mentor's MNIST table under the locked design (spec Section 12).

The mentor's numbers are not in this public repository. They are read from a
private JSON file kept in Google Drive, keyed by the row labels below.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from apc.train import RunConfig

LEARNING_RATES = (0.03, 0.1, 0.3)
SEEDS = (0, 1, 2)

# The eight rows of the mentor's table, in his order.
ROWS = [
    ("BP", dict(method="bp")),
    ("Weak nudge PC, lambda = 0.01", dict(method="nudge", lam=0.01)),
    ("Weak nudge PC, lambda = 0.1", dict(method="nudge", lam=0.1)),
    ("BP norm matched to beta = 0.1", dict(method="nm_bp", beta=0.1)),
    ("Anchored PC, beta = 0.1", dict(method="blend", beta=0.1)),
    ("BP norm matched to beta = 0.5", dict(method="nm_bp", beta=0.5)),
    ("Anchored PC, beta = 0.5", dict(method="blend", beta=0.5)),
    ("Standard PC", dict(method="pc")),
]


def row_label(config: dict) -> str:
    """The table row a run belongs to, from its saved config."""
    for label, spec in ROWS:
        if all(config.get(k) == v for k, v in spec.items()):
            return label
    raise ValueError(f"no Stage A row for {config}")


def stage_a_configs(locked: dict, lrs: tuple[float, ...] = LEARNING_RATES,
                    seeds: tuple[int, ...] = SEEDS) -> list[RunConfig]:
    """Every row at every learning rate and seed, with the locked settings."""
    common = {k: locked[k] for k in ("activation", "eta", "T_pc", "batch_size", "clip_c")}
    cfgs = []
    for _, spec in ROWS:
        extra = {"T_lam": locked["T_nudge"][spec["lam"]]} if spec["method"] == "nudge" else {}
        for lr in lrs:
            for seed in seeds:
                cfgs.append(RunConfig(alpha=lr, seed=seed, **common, **spec, **extra))
    return cfgs


def load_mentor_table(path: str | Path) -> dict:
    """{row label: {"accuracy": [mean %, sd], "cross_entropy": [mean, sd]}}."""
    return json.loads(Path(path).read_text())


def _ce(r: dict) -> float:
    return r["final"]["cross_entropy"] if r["final"] else math.inf


def _sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize_stage_a(results: list[dict], mentor: dict | None = None) -> list[dict]:
    """One record per row: the chosen rate, every seed, means and spreads,
    and the mentor's values with the differences (ours minus his). Section 12
    applies no pass or fail threshold, so none is computed here."""
    grouped: dict[str, dict[float, list[dict]]] = {}
    for r in results:
        grouped.setdefault(row_label(r["config"]), {}).setdefault(r["config"]["alpha"], []).append(r)
    out = []
    for label, _ in ROWS:
        by_lr = grouped.get(label)
        if not by_lr:
            continue
        mean_by_lr = {lr: statistics.mean(_ce(r) for r in rs) for lr, rs in sorted(by_lr.items())}
        chosen = min(mean_by_lr, key=mean_by_lr.get)
        runs = sorted(by_lr[chosen], key=lambda r: r["config"]["seed"])
        stable = [r for r in runs if r["final"]]
        ce = [r["final"]["cross_entropy"] for r in stable]
        acc = [100 * r["final"]["accuracy"] for r in stable]
        row = {
            "row": label,
            "chosen_lr": chosen,
            "mean_ce_by_lr": mean_by_lr,
            "seeds": [r["config"]["seed"] for r in runs],
            "statuses": [r["status"] for r in runs],
            "ce_by_seed": ce,
            "accuracy_by_seed": acc,
            "ce_mean": statistics.mean(ce) if ce else math.nan,
            "ce_sd": _sd(ce),
            "accuracy_mean": statistics.mean(acc) if acc else math.nan,
            "accuracy_sd": _sd(acc),
            "convergence_failures": sum(r["convergence_failures"] for r in runs),
            "convergence_checks": sum(r["convergence_checks"] for r in runs),
        }
        if mentor and label in mentor:
            m = mentor[label]
            row.update(mentor_accuracy=m["accuracy"], mentor_ce=m["cross_entropy"],
                       accuracy_diff=row["accuracy_mean"] - m["accuracy"][0],
                       ce_diff=row["ce_mean"] - m["cross_entropy"][0])
        out.append(row)
    return out