"""The network, the feedforward pass and the energy E_lambda.

Notation follows the spec (Section 2.2). Layer l = 1, ..., L has weights
W_l and bias b_l and predicts the next activity from the one below:

    mu_l = f_l(W_l z_{l-1} + b_l)

with the activation f (ACTIVATION below) on hidden layers and none on the
output layer L, whose prediction mu_L is the logits. The input z_0 = x is
fixed. The hidden activities z_1, ..., z_{L-1} are the variables that
inference moves.

The energy of one image is

    E_lambda = sum_{l<L} 0.5 * ||z_l - mu_l||^2 + lambda * CE(mu_L, y)

Batch convention: each image has its own energy and its own activities.
Inference moves an image's activities using that image's energy alone, and
the weight gradient is the batch average, matching the averaged loss of BP.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LAYER_SIZES = (784, 128, 64, 10)


# Hidden layer activation. tanh was chosen on MNIST in step 3: with ReLU,
# PC inference stalls at the corner and never meets the Section 9.1
# criteria (activity ratio about 0.06 at every T), while tanh passes at
# T = 200. Tests switch it with pytest's monkeypatch.
ACTIVATION = "tanh"
ACTIVATIONS = {"relu": torch.relu, "tanh": torch.tanh, "softplus": F.softplus}
# Derivatives for the hand written gradients. ReLU uses a > 0, so its slope
# at exactly zero is 0, the same convention as autograd.
DERIVATIVES = {
    "relu": lambda a: (a > 0).to(a.dtype),
    "tanh": lambda a: 1 - torch.tanh(a) ** 2,
    "softplus": torch.sigmoid,
}

# [(W_1, b_1), ..., (W_L, b_L)], W_l with shape (out, in), as in torch.nn.Linear.
Params = list[tuple[torch.Tensor, torch.Tensor]]


def init_params(seed: int, sizes: tuple[int, ...] = LAYER_SIZES,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32) -> Params:
    """PyTorch's default Linear initialization, drawn from a generator seeded with seed.

    torch.nn.Linear draws W and b from U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
    The numbers are drawn on the CPU in float64 and then converted, so a
    seed gives the same weights on any device.
    """
    gen = torch.Generator().manual_seed(seed)
    params: Params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(fan_in)
        W = (torch.rand(fan_out, fan_in, generator=gen, dtype=torch.float64) * 2 - 1) * bound
        b = (torch.rand(fan_out, generator=gen, dtype=torch.float64) * 2 - 1) * bound
        params.append((W.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)))
    return params


def predict(params: Params, l: int, z_prev: torch.Tensor) -> torch.Tensor:
    """mu_l, the prediction of layer l (1 to L) from the activity below it."""
    W, b = params[l - 1]
    pre = z_prev @ W.transpose(-1, -2) + b.unsqueeze(-2)
    return pre if l == len(params) else ACTIVATIONS[ACTIVATION](pre)


def feedforward_state(params: Params, x: torch.Tensor) -> list[torch.Tensor]:
    """Hidden activities [z_1, ..., z_{L-1}] at the feedforward state, z_l = mu_l."""
    hidden = []
    z = x
    for l in range(1, len(params)):
        z = predict(params, l, z)
        hidden.append(z.detach().clone())
    return hidden


def errors(params: Params, x: torch.Tensor, hidden: list[torch.Tensor]) -> list[torch.Tensor]:
    """Prediction errors [eps_1, ..., eps_{L-1}], eps_l = z_l - mu_l."""
    out = []
    z_prev = x
    for l, z in enumerate(hidden, start=1):
        out.append(z - predict(params, l, z_prev))
        z_prev = z
    return out


def output_logits(params: Params, hidden: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """mu_L, predicted from the top hidden activity (or from x if there is none)."""
    top = hidden[-1] if hidden else x
    return predict(params, len(params), top)


def energy_per_image(params: Params, x: torch.Tensor, hidden: list[torch.Tensor],
                     y: torch.Tensor, lam: float) -> torch.Tensor:
    """E_lambda for each image in the batch, shape (B,)."""
    total = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    for eps in errors(params, x, hidden):
        total = total + 0.5 * (eps ** 2).sum(dim=1)
    logits = output_logits(params, hidden, x)
    return total + lam * F.cross_entropy(logits, y, reduction="none")


def _leaves(params: Params) -> Params:
    return [(W.detach().requires_grad_(True), b.detach().requires_grad_(True)) for W, b in params]


def _pairs(flat: tuple[torch.Tensor, ...]) -> Params:
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]


def energy_weight_grad_autograd(params: Params, x: torch.Tensor, hidden: list[torch.Tensor],
                       y: torch.Tensor, lam: float) -> Params:
    """Gradient of the batch average energy with respect to the weights.

    The activities are held fixed: this is the partial derivative at the
    given state, and no gradient flows into the activities (Section 6.1).
    """
    leaves = _leaves(params)
    hidden = [z.detach() for z in hidden]
    E = energy_per_image(leaves, x, hidden, y, lam).mean()
    flat = [t for pair in leaves for t in pair]
    return _pairs(torch.autograd.grad(E, flat))



def energy_activity_grad_autograd(params: Params, x: torch.Tensor, hidden: list[torch.Tensor],
                         y: torch.Tensor, lam: float) -> list[torch.Tensor]:
    """Gradient of each image's own energy with respect to its hidden activities.

    The weights are held fixed. Summing the per image energies gives each
    image the full gradient of its own energy, because no image's energy
    depends on another image's activities (the batch convention above).
    """
    hidden = [z.detach().requires_grad_(True) for z in hidden]
    fixed = [(W.detach(), b.detach()) for W, b in params]
    E = energy_per_image(fixed, x, hidden, y, lam).sum()
    return list(torch.autograd.grad(E, hidden))




# Hand written gradients (step 6b). These are the ones every method uses.
# The autograd versions above stay as references for the tests. They also
# accept a leading seed dimension (weights (S, out, in), batches (S, B, d)),
# which batched.py uses to train several seeds at once.

def _parts(params: Params, x: torch.Tensor, hidden: list[torch.Tensor], y: torch.Tensor):
    """Inputs to every layer, pre-activations a_l, errors eps_l and softmax(a_L) - y."""
    zs = [x] + hidden
    pre = [zs[l - 1] @ W.transpose(-1, -2) + b.unsqueeze(-2)
           for l, (W, b) in enumerate(params, start=1)]
    f = ACTIVATIONS[ACTIVATION]
    eps = [zs[l] - f(pre[l - 1]) for l in range(1, len(params))]
    logits = pre[-1]
    p_minus_y = torch.softmax(logits, dim=-1) - F.one_hot(y, logits.shape[-1]).to(logits.dtype)
    return zs, pre, eps, p_minus_y


def energy_activity_grad(params: Params, x: torch.Tensor, hidden: list[torch.Tensor],
                         y: torch.Tensor, lam: float) -> list[torch.Tensor]:
    """dE/dz_l for each image, written out:

        dE/dz_l     = eps_l - (eps_{l+1} * f'(a_{l+1})) W_{l+1}     lower hidden layers
        dE/dz_{L-1} = eps_{L-1} + lam (softmax(a_L) - y) W_L         top hidden layer
    """
    zs, pre, eps, p_minus_y = _parts(params, x, hidden, y)
    df = DERIVATIVES[ACTIVATION]
    L = len(params)
    out = []
    for l in range(1, L):
        if l < L - 1:
            out.append(eps[l - 1] - (eps[l] * df(pre[l])) @ params[l][0])
        else:
            out.append(eps[l - 1] + lam * p_minus_y @ params[L - 1][0])
    return out


def energy_weight_grad(params: Params, x: torch.Tensor, hidden: list[torch.Tensor],
                       y: torch.Tensor, lam: float) -> Params:
    """dE/dtheta averaged over the batch, with the activities held fixed:

        dE/dW_l = -(1/B) (eps_l * f'(a_l))^T z_{l-1}     hidden layers
        dE/dW_L =  (lam/B) (softmax(a_L) - y)^T z_{L-1}   output layer

    and the biases the same with the z factor replaced by a sum over the batch.
    """
    zs, pre, eps, p_minus_y = _parts(params, x, hidden, y)
    df = DERIVATIVES[ACTIVATION]
    B = x.shape[-2]
    grads = []
    for l in range(1, len(params)):
        r = eps[l - 1] * df(pre[l - 1])
        grads.append((-(r.transpose(-1, -2) @ zs[l - 1]) / B, -r.sum(dim=-2) / B))
    d = lam * p_minus_y / B
    grads.append((d.transpose(-1, -2) @ zs[-1], d.sum(dim=-2)))
    return grads