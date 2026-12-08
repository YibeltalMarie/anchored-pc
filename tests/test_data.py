"""Step 1 checks on the MNIST split and batch order.

These need the MNIST files. They run when APC_DATA_DIR points at a data
folder (the Colab driver sets it) and are skipped otherwise.
"""

import os

import pytest
import torch

from apc import data

ROOT = os.environ.get("APC_DATA_DIR")
pytestmark = pytest.mark.skipif(ROOT is None, reason="set APC_DATA_DIR to run data tests")


@pytest.fixture(scope="module")
def splits():
    return data.load_train_val(ROOT)


def test_split_sizes_and_no_overlap(splits):
    train, val = splits
    assert len(train) == 55_000 and len(val) == 5_000
    all_idx = torch.cat([train.idx, val.idx])
    assert len(torch.unique(all_idx)) == 60_000


def test_split_is_the_same_every_time(splits):
    train, val = splits
    train2, val2 = data.load_train_val(ROOT)
    assert torch.equal(val.idx, val2.idx) and torch.equal(train.idx, train2.idx)


def test_pixels_and_labels(splits):
    train, _ = splits
    assert train.x.shape == (55_000, 784) and train.x.dtype == torch.float32
    assert train.x.min() >= 0 and train.x.max() <= 1
    assert set(train.y.unique().tolist()) == set(range(10))


def test_test_set_is_locked():
    with pytest.raises(RuntimeError):
        data.load_test(ROOT)


def test_batch_order_depends_only_on_seed(splits):
    train, _ = splits
    s0, s0_again = data.BatchStream(train, 128, seed=0), data.BatchStream(train, 128, seed=0)
    for _ in range(3):
        xa, ya = next(s0)
        xb, yb = next(s0_again)
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    first_seed0 = next(data.BatchStream(train, 128, seed=0))[1]
    first_seed1 = next(data.BatchStream(train, 128, seed=1))[1]
    assert not torch.equal(first_seed0, first_seed1)