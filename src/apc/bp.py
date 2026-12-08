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