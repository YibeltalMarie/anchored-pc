"""Step 0 checks: the package imports, seeds repeat, and runs are recorded."""

import json

import pytest
import torch

from apc import env


def test_set_determinism_turns_on_deterministic_mode():
    env.set_determinism()
    assert torch.are_deterministic_algorithms_enabled()


def test_same_seed_gives_same_numbers():
    torch.manual_seed(0)
    a = torch.randn(1000)
    torch.manual_seed(0)
    b = torch.randn(1000)
    torch.manual_seed(1)
    c = torch.randn(1000)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_matmul_repeats_exactly():
    env.set_determinism()
    torch.manual_seed(0)
    x = torch.randn(512, 784, device="cuda")
    w = torch.randn(784, 128, device="cuda")
    assert torch.equal(x @ w, x @ w)


def test_environment_info_is_recorded(tmp_path):
    info = env.environment_info()
    for key in ("timestamp", "python", "torch", "cuda_available", "git_commit"):
        assert key in info
    path = env.write_environment(info, tmp_path / "env" / "info.json")
    assert json.loads(path.read_text()) == info
