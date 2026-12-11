"""Calibration of batch size and clipping threshold on BP alone (spec Section 8)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from apc import data
from apc.batched import run_many_batched
from apc.train import RunConfig

MENTOR_BP_CE = 0.328     # BP validation cross entropy in the mentor's table
TIE = 0.001              # Section 8: distances within this of each other count as a tie
PREFERRED_BATCH = 128    # chosen on a tie
QUANTILE = 0.95          # clipping fires on about 5% of BP updates


def clip_threshold(grad_norms: list[float], q: float = QUANTILE) -> float:
    """The q quantile of the gradient norms, with linear interpolation."""
    return torch.quantile(torch.tensor(grad_norms, dtype=torch.float64), q).item()


def choose_batch_size(mean_ce: dict[int, float], target: float = MENTOR_BP_CE,
                      tie: float = TIE, preferred: int = PREFERRED_BATCH) -> int:
    """The batch size whose mean CE is closest to the target, with the tie rule."""
    dist = {b: abs(ce - target) for b, ce in mean_ce.items()}
    best = min(dist, key=dist.get)
    if preferred in dist and dist[preferred] - dist[best] < tie:
        return preferred
    return best


def _grad_norms(out_dir: Path, name: str) -> list[float]:
    lines = (out_dir / name / "log.jsonl").read_text().splitlines()
    return [json.loads(line)["grad_norm"] for line in lines]


def calibrate(train_split: data.Split, val_split: data.Split, out_dir: str | Path,
              environment: dict, batch_sizes: tuple[int, ...] = (64, 128),
              seeds: tuple[int, ...] = (0, 1, 2), alpha: float = 0.3, **overrides) -> dict:
    """Run the four Section 8 steps and return the evidence and the choice."""
    out_dir = Path(out_dir)
    rows = {}
    for bs in batch_sizes:
        free_dir = out_dir / f"bs{bs}_unclipped"
        free = [RunConfig(method="bp", alpha=alpha, seed=s, batch_size=bs, **overrides) for s in seeds]
        free_res = run_many_batched(free, train_split, val_split, free_dir, environment)
        norms = [n for c in free for n in _grad_norms(free_dir, c.name)]
        c_bs = clip_threshold(norms)
        clipped = [RunConfig(method="bp", alpha=alpha, seed=s, batch_size=bs, clip_c=c_bs, **overrides)
                   for s in seeds]
        clip_res = run_many_batched(clipped, train_split, val_split, out_dir / f"bs{bs}_clipped",
                                    environment)
        ce = [r["final"]["cross_entropy"] for r in clip_res]
        rows[bs] = {
            "clip_c": c_bs,
            "unclipped_ce": [r["final"]["cross_entropy"] for r in free_res],
            "clipped_ce": ce,
            "clipped_accuracy": [r["final"]["accuracy"] for r in clip_res],
            "clipped_fraction": [r["clipped_fraction"] for r in clip_res],
            "mean_clipped_ce": statistics.mean(ce),
            "distance_to_mentor": abs(statistics.mean(ce) - MENTOR_BP_CE),
        }
    chosen = choose_batch_size({bs: r["mean_clipped_ce"] for bs, r in rows.items()})
    result = {"target_ce": MENTOR_BP_CE, "alpha": alpha, "seeds": list(seeds), "by_batch_size": rows,
              "batch_size": chosen, "clip_c": rows[chosen]["clip_c"]}
    (out_dir / "calibration.json").write_text(json.dumps({**result, "environment": environment}, indent=2))
    return result"""Calibration of batch size and clipping threshold on BP alone (spec Section 8)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from apc import data
from apc.batched import run_many_batched
from apc.train import RunConfig

MENTOR_BP_CE = 0.328     # BP validation cross entropy in the mentor's table
TIE = 0.001              # Section 8: distances within this of each other count as a tie
PREFERRED_BATCH = 128    # chosen on a tie
QUANTILE = 0.95          # clipping fires on about 5% of BP updates


def clip_threshold(grad_norms: list[float], q: float = QUANTILE) -> float:
    """The q quantile of the gradient norms, with linear interpolation."""
    return torch.quantile(torch.tensor(grad_norms, dtype=torch.float64), q).item()


def choose_batch_size(mean_ce: dict[int, float], target: float = MENTOR_BP_CE,
                      tie: float = TIE, preferred: int = PREFERRED_BATCH) -> int:
    """The batch size whose mean CE is closest to the target, with the tie rule."""
    dist = {b: abs(ce - target) for b, ce in mean_ce.items()}
    best = min(dist, key=dist.get)
    if preferred in dist and dist[preferred] - dist[best] < tie:
        return preferred
    return best


def _grad_norms(out_dir: Path, name: str) -> list[float]:
    lines = (out_dir / name / "log.jsonl").read_text().splitlines()
    return [json.loads(line)["grad_norm"] for line in lines]


def calibrate(train_split: data.Split, val_split: data.Split, out_dir: str | Path,
              environment: dict, batch_sizes: tuple[int, ...] = (64, 128),
              seeds: tuple[int, ...] = (0, 1, 2), alpha: float = 0.3, **overrides) -> dict:
    """Run the four Section 8 steps and return the evidence and the choice."""
    out_dir = Path(out_dir)
    rows = {}
    for bs in batch_sizes:
        free_dir = out_dir / f"bs{bs}_unclipped"
        free = [RunConfig(method="bp", alpha=alpha, seed=s, batch_size=bs, **overrides) for s in seeds]
        free_res = run_many_batched(free, train_split, val_split, free_dir, environment)
        norms = [n for c in free for n in _grad_norms(free_dir, c.name)]
        c_bs = clip_threshold(norms)
        clipped = [RunConfig(method="bp", alpha=alpha, seed=s, batch_size=bs, clip_c=c_bs, **overrides)
                   for s in seeds]
        clip_res = run_many_batched(clipped, train_split, val_split, out_dir / f"bs{bs}_clipped",
                                    environment)
        ce = [r["final"]["cross_entropy"] for r in clip_res]
        rows[bs] = {
            "clip_c": c_bs,
            "unclipped_ce": [r["final"]["cross_entropy"] for r in free_res],
            "clipped_ce": ce,
            "clipped_accuracy": [r["final"]["accuracy"] for r in clip_res],
            "clipped_fraction": [r["clipped_fraction"] for r in clip_res],
            "mean_clipped_ce": statistics.mean(ce),
            "distance_to_mentor": abs(statistics.mean(ce) - MENTOR_BP_CE),
        }
    chosen = choose_batch_size({bs: r["mean_clipped_ce"] for bs, r in rows.items()})
    result = {"target_ce": MENTOR_BP_CE, "alpha": alpha, "seeds": list(seeds), "by_batch_size": rows,
              "batch_size": chosen, "clip_c": rows[chosen]["clip_c"]}
    (out_dir / "calibration.json").write_text(json.dumps({**result, "environment": environment}, indent=2))
    return result