"""Several seeds trained side by side on one GPU (step 6b).

Every tensor gains a leading seed dimension S: weights (S, out, in), biases
(S, out), batches (S, B, 784), activities (S, B, h). The model's gradient
functions already accept these shapes, and seeds never mix: each seed's
numbers depend only on its own weights and its own batches.

Norms, clipping, end states and logs are kept per seed, and each seed's
result is saved exactly like a single run. A seed run in a group can differ
from the same seed run alone in the last float32 bits, because the GPU picks
different kernels for different sizes, so every result records the seeds it
ran with.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from apc import data, model
from apc.anchor import anchor_grad
from apc.blend import mix, scale
from apc.bp import forward
from apc.diagnostics import FLOOR
from apc.model import Params, energy_activity_grad, energy_weight_grad, feedforward_state, init_params
from apc.pc import ACTIVITY_TOL, GRAD_TOL, relax
from apc.train import RunConfig, load_run, lr_at, save_run, summarize


def stack(param_list: list[Params]) -> Params:
    """[params of seed 0, params of seed 1, ...] as one set with a seed dimension."""
    return [(torch.stack([p[l][0] for p in param_list]), torch.stack([p[l][1] for p in param_list]))
            for l in range(len(param_list[0]))]


def unstack(params: Params, s: int) -> Params:
    return [(W[s], b[s]) for W, b in params]


def seed_norm(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Global L2 norm of each seed, shape (S,), computed in float64."""
    return torch.sqrt(sum((t.double() ** 2).flatten(1).sum(dim=1) for t in tensors))


def _flat(g: Params) -> list[torch.Tensor]:
    return [t for pair in g for t in pair]


def seed_dot(a: Params, b: Params) -> torch.Tensor:
    """Dot product of each seed's two gradients, shape (S,), in float64."""
    return sum((p.double() * q.double()).flatten(1).sum(dim=1) for p, q in zip(_flat(a), _flat(b)))

def seed_scale(g: Params, factor: torch.Tensor) -> Params:
    """Multiply each seed's gradient by its own factor (shape (S,))."""
    out = []
    for W, b in g:
        f = factor.to(W.dtype)
        out.append((W * f.view(-1, 1, 1), b * f.view(-1, 1)))
    return out


def seed_clip(g: Params, c: float) -> tuple[Params, torch.Tensor, torch.Tensor]:
    """Clip each seed to norm c. Returns (clipped, norm before, clipped mask)."""
    n = seed_norm(_flat(g))
    clipped = n > c
    factor = torch.where(clipped, c / n.clamp_min(FLOOR), torch.ones_like(n))
    return seed_scale(g, factor), n, clipped


def seed_norm_matched(g_a: Params, g_pc: Params, beta: float,
                      c: float) -> tuple[Params, torch.Tensor]:
    """Norm matched BP for each seed (Section 6.5). Returns (gradient, skipped mask)."""
    n_a = seed_norm(_flat(g_a))
    target = seed_norm(_flat(seed_clip(mix(g_a, g_pc, beta), c)[0]))
    skipped = n_a < FLOOR
    factor = torch.where(skipped, torch.zeros_like(n_a), target / n_a.clamp_min(FLOOR))
    return seed_scale(g_a, factor), skipped


def seed_norm_matched_layer(g_a: Params, g_pc: Params, beta: float,
                            c: float) -> tuple[Params, torch.Tensor]:
    """Per layer norm matching for each seed (Section 20.2, B). Returns (gradient, skipped mask)."""
    target = seed_clip(mix(g_a, g_pc, beta), c)[0]
    out = []
    for (Wa, ba), (Wt, bt) in zip(g_a, target):
        n_a = seed_norm([Wa, ba])
        factor = torch.where(n_a < FLOOR, torch.zeros_like(n_a), seed_norm([Wt, bt]) / n_a.clamp_min(FLOOR))
        out += seed_scale([(Wa, ba)], factor)
    return out, seed_norm(_flat(g_a)) < FLOOR


def seed_relax_and_read(params: Params, x: torch.Tensor, y: torch.Tensor, T: int, eta: float,
                        lam: float, check: bool) -> tuple[Params, dict | None]:
    """pc.relax_and_read with every norm and ratio kept per seed."""
    z0 = feedforward_state(params, x)
    a0 = seed_norm(energy_activity_grad(params, x, z0, y, lam)) if check else None
    zT = relax(params, x, y, lam, eta, T, z0)
    g_T = energy_weight_grad(params, x, zT, y, lam)
    if not check:
        return g_T, None
    z2T = relax(params, x, y, lam, eta, T, zT)
    g_2T = energy_weight_grad(params, x, z2T, y, lam)
    a2T = seed_norm(energy_activity_grad(params, x, z2T, y, lam))
    g2T_norm = seed_norm(_flat(g_2T))
    diff = seed_norm([a - b for a, b in zip(_flat(g_2T), _flat(g_T))])
    activity_ratio = a2T / a0.clamp_min(FLOOR)
    grad_change = diff / g2T_norm.clamp_min(FLOOR)
    return g_T, {"activity_ratio": activity_ratio, "grad_change": grad_change,
                 "passed": (activity_ratio <= ACTIVITY_TOL) & (grad_change <= GRAD_TOL)}


def seed_update(cfg: RunConfig, params: Params, x: torch.Tensor, y: torch.Tensor,
                check: bool) -> tuple[Params, dict]:
    """train.compute_update for all seeds at once. Values in info are (S,) tensors."""
    c = math.inf if cfg.clip_c is None else cfg.clip_c
    conv = None
    info: dict = {}
    if cfg.method == "bp":
        g = anchor_grad(params, x, y)  # equals BP; written with batched gradients
    elif cfg.method == "pc":
        g, conv = seed_relax_and_read(params, x, y, cfg.T_pc, cfg.eta, 1.0, check)
    elif cfg.method == "nudge":
        g, conv = seed_relax_and_read(params, x, y, cfg.T_lam, cfg.eta, cfg.lam, check)
        g = scale(g, 1.0 / cfg.lam)
    else:
        g_a = anchor_grad(params, x, y)
        g_pc, conv = seed_relax_and_read(params, x, y, cfg.T_pc, cfg.eta, 1.0, check)
        if cfg.method == "blend":
            g = mix(g_a, g_pc, cfg.beta)
            if cfg.nudge_diag and check:
                G, _ = seed_relax_and_read(params, x, y, cfg.T_lam, cfg.eta, cfg.beta, False)
                G = scale(G, 1.0 / cfg.beta)
                n_g, n_G = seed_norm(_flat(g)), seed_norm(_flat(G))
                diff = seed_norm([a - b for a, b in zip(_flat(G), _flat(g))])
                info.update(nudge_cos=seed_dot(g, G) / (n_g * n_G).clamp_min(FLOOR),
                            nudge_norm_ratio=n_G / n_g.clamp_min(FLOOR),
                            nudge_gap=diff / n_g.clamp_min(FLOOR))
        elif cfg.method == "nm_bp":
            g, info["skipped"] = seed_norm_matched(g_a, g_pc, cfg.beta, c)
            c = math.inf
        else:
            g, info["skipped"] = seed_norm_matched_layer(g_a, g_pc, cfg.beta, c)
            c = math.inf
    g, info["grad_norm"], info["clipped"] = seed_clip(g, c)
    if conv is not None:
        info.update(activity_ratio=conv["activity_ratio"], grad_change=conv["grad_change"],
                    converged=conv["passed"])
    return g, info


def seed_evaluate(params: Params, x: torch.Tensor, y: torch.Tensor) -> list[dict]:
    """Cross entropy and accuracy of every seed on one shared split."""
    with torch.no_grad():
        logits = forward(params, x)  # (S, N, K): x is shared, so it broadcasts over seeds
        target = y.expand(logits.shape[0], -1)
        ce = F.cross_entropy(logits.transpose(1, 2), target, reduction="none").mean(dim=1)
        acc = (logits.argmax(dim=-1) == target).double().mean(dim=1)
    return [{"cross_entropy": c, "accuracy": a} for c, a in zip(ce.tolist(), acc.tolist())]


def _seed_loss(params: Params, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = forward(params, x)
    return F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(dim=1)


def _seed_finite(params: Params) -> torch.Tensor:
    ok = None
    for t in _flat(params):
        f = torch.isfinite(t).flatten(1).all(dim=1)
        ok = f if ok is None else ok & f
    return ok


def _key(cfg: RunConfig) -> tuple:
    d = asdict(cfg)
    d.pop("seed")
    return tuple(sorted(d.items()))


def train_batched(cfgs: list[RunConfig], train_split: data.Split,
                  val_split: data.Split) -> list[tuple[dict, list[dict], Params]]:
    """Train configurations that differ only in seed, all at once.

    Returns one (result, log, final parameters) per configuration, in order,
    in the same form as train.train.
    """
    if len({_key(c) for c in cfgs}) != 1:
        raise ValueError("batched configurations may differ only in seed")
    seeds = [c.seed for c in cfgs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("each seed may appear once")
    base = cfgs[0]
    if model.ACTIVATION != base.activation:
        raise RuntimeError(f"config wants {base.activation}, model uses {model.ACTIVATION}")
    S = len(cfgs)
    dev, dt = train_split.x.device, train_split.x.dtype
    params = stack([init_params(s, sizes=base.sizes, device=dev, dtype=dt) for s in seeds])
    streams = [data.BatchStream(train_split, base.batch_size, s) for s in seeds]
    logs: list[list[dict]] = [[] for _ in range(S)]
    curves: list[list[dict]] = [[] for _ in range(S)]
    failed_at: list[int | None] = [None] * S
    start = time.perf_counter()
    for t in range(1, base.n_updates + 1):
        batches = [next(st) for st in streams]
        x = torch.stack([b[0] for b in batches])
        y = torch.stack([b[1] for b in batches])
        check = base.method != "bp" and (t == 1 or t % base.check_every == 0)
        loss = _seed_loss(params, x, y)
        g, info = seed_update(base, params, x, y, check)
        a = lr_at(base, t)
        params = [(W - a * gW, b - a * gb) for (W, b), (gW, gb) in zip(params, g)]
        finite = _seed_finite(params) & torch.isfinite(loss) & torch.isfinite(info["grad_norm"])
        loss_l, finite_l = loss.tolist(), finite.tolist()
        info_l = {k: v.tolist() for k, v in info.items()}
        for s in range(S):
            if failed_at[s] is not None:
                continue
            logs[s].append({"update": t, "batch_loss": loss_l[s],
                            **{k: v[s] for k, v in info_l.items()}})
            if not finite_l[s]:
                failed_at[s] = t
        if all(f is not None for f in failed_at):
            break
        if t % base.eval_every == 0 or t == base.n_updates:
            for s, ev in enumerate(seed_evaluate(params, val_split.x, val_split.y)):
                if failed_at[s] is None:
                    curves[s].append({"update": t, **ev})
    seconds = time.perf_counter() - start
    finals = seed_evaluate(params, val_split.x, val_split.y)
    out = []
    for s, cfg in enumerate(cfgs):
        final = None if failed_at[s] else finals[s]
        result = summarize(cfg, logs[s], curves[s], final, failed_at[s], seconds)
        result["batched_with"] = seeds
        out.append((result, logs[s], unstack(params, s)))
    return out


def run_many_batched(cfgs: list[RunConfig], train_split: data.Split, val_split: data.Split,
                     out_dir, environment: dict, save_params: bool = False) -> list[dict]:
    """Group configurations that differ only in seed, run each group together,
    skip finished runs, and save every seed like a single run. With
    save_params, each run's final weights are also saved as params.pt, written
    before result.json so a finished run always has its weights."""
    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise ValueError("two configurations share a run name")
    groups: dict[tuple, list[RunConfig]] = {}
    for c in cfgs:
        groups.setdefault(_key(c), []).append(c)
    by_name: dict[str, dict] = {}
    for g_i, group in enumerate(groups.values(), start=1):
        pending = []
        for c in group:
            done = load_run(out_dir, c.name)
            if done is None:
                pending.append(c)
            else:
                by_name[c.name] = {**done, "resumed": True}
        label = f"[group {g_i}/{len(groups)}] {group[0].name.rsplit('_seed', 1)[0]}"
        if not pending:
            print(f"{label}: {len(group)} seeds already done")
            continue
        for result, log, params in train_batched(pending, train_split, val_split):
            if save_params:
                run_dir = Path(out_dir) / result["name"]
                run_dir.mkdir(parents=True, exist_ok=True)
                torch.save([(W.detach().cpu(), b.detach().cpu()) for W, b in params],
                           run_dir / "params.pt")
            save_run(out_dir, result, log, environment)
            by_name[result["name"]] = {**result, "resumed": False}
        statuses = [by_name[c.name]["status"] for c in group]
        print(f"{label}: {len(pending)} seeds run in {by_name[pending[0].name]['seconds']:.0f} s, "
              f"{statuses.count('stable')} of {len(group)} stable")
    return [by_name[n] for n in names]