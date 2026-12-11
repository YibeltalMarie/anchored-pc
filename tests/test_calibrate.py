"""Step 7 checks: the calibration rules of Section 8."""

import pytest
import torch

from apc import data
from apc.calibrate import calibrate, choose_batch_size, clip_threshold

SIZES = (20, 16, 12, 5)


def test_clip_threshold_is_the_95th_percentile():
    assert clip_threshold([float(v) for v in range(101)]) == pytest.approx(95.0)
    assert clip_threshold([1.0, 2.0], q=0.5) == pytest.approx(1.5)


def test_choose_batch_size_picks_the_closest():
    assert choose_batch_size({64: 0.330, 128: 0.340}) == 64
    assert choose_batch_size({64: 0.345, 128: 0.331}) == 128


def test_choose_batch_size_prefers_128_on_a_tie():
    # 64 is closer by 0.0005, less than the 0.001 tie margin
    assert choose_batch_size({64: 0.3285, 128: 0.3290}) == 128
    # 64 is closer by 0.002, a real difference
    assert choose_batch_size({64: 0.329, 128: 0.331}) == 64


def test_calibrate_runs_end_to_end(tmp_path):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(640, SIZES[0], generator=gen, dtype=torch.float64)
    y = (x @ torch.randn(SIZES[0], SIZES[-1], generator=gen, dtype=torch.float64)).argmax(dim=1)
    idx = torch.arange(640)
    tr, va = data.Split(x[:512], y[:512], idx[:512]), data.Split(x[512:], y[512:], idx[512:])
    out = calibrate(tr, va, tmp_path, {}, batch_sizes=(16, 32), seeds=(0, 1), alpha=0.5,
                    sizes=SIZES, n_updates=20, eval_every=10)
    assert out["batch_size"] in (16, 32)
    assert out["clip_c"] == out["by_batch_size"][out["batch_size"]]["clip_c"] > 0
    for row in out["by_batch_size"].values():
        assert len(row["clipped_ce"]) == 2 and 0.0 <= min(row["clipped_fraction"])
    assert (tmp_path / "calibration.json").exists()