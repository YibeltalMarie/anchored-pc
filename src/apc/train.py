"""One training run for any method, with logging, end states and resume.

Spec references: update rule (6.3), norm matched BP (6.5), convergence
logging (9.2), value checks (9.4), end states (14), run management (16).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from apc import bp, data, model
from apc.anchor import anchor_grad
from apc.blend import clip, mix, norm_matched_from_parts, norm_matched_layer_from_parts, scale
from apc.diagnostics import FLOOR, cosine, norm, relative_difference
from apc.model import LAYER_SIZES, Params, init_params
from apc.pc import relax_and_read

METHODS = ("bp", "pc", "nudge", "blend", "nm_bp", "nm_layer")
SCHEDULES = ("constant", "linear", "cosine")
FLAG_FRACTION = 0.05  # Section 9.2: runs with more failed checks than this are flagged


@dataclass(frozen=True)
class RunConfig:
    """Everything that defines one run. Saved next to its results."""

    method: str
    alpha: float
    seed: int
    beta: float | None = None
    lam: float | None = None
    clip_c: float | None = None  # None means no clipping
    batch_size: int = 128
    n_updates: int = 200
    eta: float = 0.1
    T_pc: int = 200
    T_lam: int | None = None
    check_every: int = 10
    eval_every: int = 20
    sizes: tuple[int, ...] = LAYER_SIZES
    activation: str = "tanh"
    nudge_diag: bool = False  # blend only: compare with weak nudge at lam = beta (Section 15)
    schedule: str = "constant"  # learning rate schedule (follow up A, Section 20.2)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.schedule != "constant" and self.method != "bp":
            raise ValueError("learning rate schedules are registered for bp only")
        if self.method in ("blend", "nm_bp", "nm_layer"):
            if self.beta is None or not 0.0 <= self.beta <= 1.0 or self.lam is not None:
                raise ValueError("blend, nm_bp and nm_layer need beta in [0, 1] and no lam")
            if self.nudge_diag and (self.method != "blend" or self.beta == 0 or not self.T_lam):
                raise ValueError("nudge_diag needs a blend with beta > 0 and T_lam for lam = beta")
        elif self.method == "nudge":
            if not self.lam or self.lam <= 0 or not self.T_lam or self.beta is not None:
                raise ValueError("nudge needs lam > 0, T_lam and no beta")
        elif self.beta is not None or self.lam is not None:
            raise ValueError("bp and pc take neither beta nor lam")
        if self.nudge_diag and self.method != "blend":
            raise ValueError("nudge_diag applies to blend runs only")

    @property
    def name(self) -> str:
        """Method, beta or lambda, learning rate and seed (Section 16)."""
        parts = [self.method]
        if self.schedule != "constant":
            parts.append(self.schedule)
        if self.beta is not None:
            parts.append(f"beta{self.beta:g}")
        if self.lam is not None:
            parts.append(f"lam{self.lam:g}")
        parts += [f"lr{self.alpha:g}", f"seed{self.seed}"]
        return "_".join(parts)


def lr_at(cfg: RunConfig, t: int) -> float:
    """The learning rate at update t = 1, ..., n (Section 20.2, follow up A)."""
    if cfg.schedule == "linear":
        return cfg.alpha * (1 - (t - 1) / cfg.n_updates)
    if cfg.schedule == "cosine":
        return cfg.alpha * 0.5 * (1 + math.cos(math.pi * (t - 1) / cfg.n_updates))
    return cfg.alpha

def compute_update(cfg: RunConfig, params: Params, x: torch.Tensor, y: torch.Tensor,
                   check: bool = False) -> tuple[Params, dict]:
    """The clipped gradient for one update, plus what to log about it."""
    c = math.inf if cfg.clip_c is None else cfg.clip_c
    conv = None
    info: dict = {}
    if cfg.method == "bp":
        g = bp.grad(params, x, y)
    elif cfg.method == "pc":
        g, conv = relax_and_read(params, x, y, cfg.T_pc, cfg.eta, 1.0, check)
    elif cfg.method == "nudge":
        g, conv = relax_and_read(params, x, y, cfg.T_lam, cfg.eta, cfg.lam, check)
        g = scale(g, 1.0 / cfg.lam)
    else:
        g_a = anchor_grad(params, x, y)
        g_pc, conv = relax_and_read(params, x, y, cfg.T_pc, cfg.eta, 1.0, check)
        if cfg.method == "blend":
            g = mix(g_a, g_pc, cfg.beta)
            if cfg.nudge_diag and check:
                G, _ = relax_and_read(params, x, y, cfg.T_lam, cfg.eta, cfg.beta)
                G = scale(G, 1.0 / cfg.beta)
                info.update(nudge_cos=cosine(g, G), nudge_norm_ratio=norm(G) / max(norm(g), FLOOR),
                            nudge_gap=relative_difference(G, g))
        elif cfg.method == "nm_bp":
            # Norm matched BP already has the clipped blend's norm (Section 6.5).
            g, info["skipped"] = norm_matched_from_parts(g_a, g_pc, cfg.beta, c)
            c = math.inf
        else:
            # Per layer norm matching (Section 20.2, follow up B).
            g, info["skipped"] = norm_matched_layer_from_parts(g_a, g_pc, cfg.beta, c)
            c = math.inf
    info["grad_norm"] = norm(g)
    info["clipped"] = info["grad_norm"] > c
    g = clip(g, c)
    if conv is not None:
        info.update(activity_ratio=conv["activity_ratio"], grad_change=conv["grad_change"],
                    converged=conv["passed"])
    return g, info


def classify(numerical_failure: bool, final_ce: float | None, n_classes: int) -> str:
    """The three end states of Section 14."""
    if numerical_failure or final_ce is None or not math.isfinite(final_ce):
        return "numerical_failure"
    if final_ce >= math.log(n_classes):
        return "learning_failure"
    return "stable"


def _finite(params: Params) -> bool:
    return all(bool(torch.isfinite(t).all()) for pair in params for t in pair)


def train(cfg: RunConfig, train_split: data.Split,
          val_split: data.Split) -> tuple[dict, list[dict], Params]:
    """Run one configuration. Returns (result, per update log, final parameters)."""
    if model.ACTIVATION != cfg.activation:
        raise RuntimeError(f"config wants {cfg.activation}, model uses {model.ACTIVATION}")
    params = init_params(cfg.seed, sizes=cfg.sizes, device=train_split.x.device,
                         dtype=train_split.x.dtype)
    stream = data.BatchStream(train_split, cfg.batch_size, cfg.seed)
    log: list[dict] = []
    curve: list[dict] = []
    failed_at = None
    start = time.perf_counter()
    for t in range(1, cfg.n_updates + 1):
        x, y = next(stream)
        check = cfg.method != "bp" and (t == 1 or t % cfg.check_every == 0)
        batch_loss = bp.loss(params, x, y).item()
        g, info = compute_update(cfg, params, x, y, check)
        a = lr_at(cfg, t)
        params = [(W - a * gW, b - a * gb) for (W, b), (gW, gb) in zip(params, g)]
        log.append({"update": t, "batch_loss": batch_loss, **info})
        if not (math.isfinite(batch_loss) and math.isfinite(info["grad_norm"]) and _finite(params)):
            failed_at = t
            break
        if t % cfg.eval_every == 0 or t == cfg.n_updates:
            curve.append({"update": t, **bp.evaluate(params, val_split.x, val_split.y)})
    seconds = time.perf_counter() - start

    final = None if failed_at else bp.evaluate(params, val_split.x, val_split.y)
    return summarize(cfg, log, curve, final, failed_at, seconds), log, params


def summarize(cfg: RunConfig, log: list[dict], curve: list[dict], final: dict | None,
              failed_at: int | None, seconds: float) -> dict:
    """The result record of one run, shared by single and batched training."""
    checks = [r for r in log if "converged" in r]
    n_failed_checks = sum(not r["converged"] for r in checks)
    return {
        "name": cfg.name,
        "config": asdict(cfg),
        "status": classify(failed_at is not None, final and final["cross_entropy"], cfg.sizes[-1]),
        "failed_at_update": failed_at,
        "final": final,
        "curve": curve,
        "convergence_checks": len(checks),
        "convergence_failures": n_failed_checks,
        "flagged": bool(checks) and n_failed_checks / len(checks) > FLAG_FRACTION,
        "clipped_fraction": sum(r["clipped"] for r in log) / len(log),
        "skipped_steps": sum(bool(r.get("skipped")) for r in log),
        "seconds": seconds,
        "seconds_per_update": seconds / len(log),
    }

def save_run(out_dir: str | Path, result: dict, log: list[dict], environment: dict) -> None:
    """Write log.jsonl, then result.json through a temporary file.

    result.json is written last, so a run cut off by a disconnect has no
    result.json and is simply run again.
    """
    run_dir = Path(out_dir) / result["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    result["environment"] = environment
    (run_dir / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    tmp = run_dir / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(run_dir / "result.json")


def load_run(out_dir: str | Path, name: str) -> dict | None:
    """The saved result of a finished run, or None if it has not finished."""
    path = Path(out_dir) / name / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_and_save(cfg: RunConfig, train_split: data.Split, val_split: data.Split,
                 out_dir: str | Path, environment: dict) -> dict:
    """Train and save, or load the saved result if this run already finished."""
    done = load_run(out_dir, cfg.name)
    if done is not None:
        return {**done, "resumed": True}
    result, log, _ = train(cfg, train_split, val_split)
    save_run(out_dir, result, log, environment)
    return {**result, "resumed": False}

def run_many(cfgs: list[RunConfig], train_split: data.Split, val_split: data.Split,
             out_dir: str | Path, environment: dict) -> list[dict]:
    """Run a list of configurations in order, skipping finished ones."""
    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError("two configurations share a run name")
    results = []
    for i, cfg in enumerate(cfgs, start=1):
        r = run_and_save(cfg, train_split, val_split, out_dir, environment)
        note = "already done" if r["resumed"] else f"{r['seconds']:.0f} s"
        print(f"[{i}/{len(cfgs)}] {cfg.name}: {r['status']} ({note})")
        results.append(r)
    return results