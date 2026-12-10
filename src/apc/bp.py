"""The backpropagation reference: autograd on the batch average cross entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from apc.model import Params, _leaves, _pairs, predict


def forward(params: Params, x: torch.Tensor) -> torch.Tensor:
    """Logits from an ordinary forward pass."""
    z = x
    for l in range(1, len(params) + 1):
        z = predict(params, l, z)
    return z


def loss(params: Params, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Batch average cross entropy, the loss every method is scored on."""
    return F.cross_entropy(forward(params, x), y)


def grad(params: Params, x: torch.Tensor, y: torch.Tensor) -> Params:
    """The BP gradient that the exact PC anchor must reproduce (Section 6.2)."""
    leaves = _leaves(params)
    flat = [t for pair in leaves for t in pair]
    return _pairs(torch.autograd.grad(loss(leaves, x, y), flat))


@torch.no_grad()
def evaluate(params: Params, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Cross entropy and accuracy on a whole split."""
    logits = forward(params, x)
    return {
        "cross_entropy": F.cross_entropy(logits, y).item(),
        "accuracy": (logits.argmax(dim=1) == y).double().mean().item(),
    }




def sgd(params: Params, stream, alpha: float, n_updates: int) -> Params:
    """Plain SGD on the BP gradient with no clipping. Returns new parameters.

    Used for the second weight snapshot when choosing T (Section 9.2).
    The stream is anything that gives (x, y) batches through next().
    """
    params = [(W.clone(), b.clone()) for W, b in params]
    for _ in range(n_updates):
        x, y = next(stream)
        g = grad(params, x, y)
        params = [(W - alpha * gW, b - alpha * gb) for (W, b), (gW, gb) in zip(params, g)]
    return params