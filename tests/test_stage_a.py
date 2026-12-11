"""Step 8 checks: locked settings, Stage A configurations and the summary table."""

import math

import pytest

from apc.config import locked_settings
from apc.stage_a import ROWS, row_label, stage_a_configs, summarize_stage_a

LOCKED = {"activation": "tanh", "eta": 0.1, "T_pc": 200, "batch_size": 128, "clip_c": 0.9,
          "T_nudge": {0.01: 200, 0.1: 200, 0.25: 200, 0.5: 200, 0.75: 200, 1.0: 200}}


def write_configs(folder, activation="tanh"):
    (folder / "inference.yaml").write_text(
        f"activation: {activation}\neta: 0.1\nT_pc: 200\nT_nudge:\n  0.01: 200\n  0.1: 150\n")
    (folder / "calibration.yaml").write_text("batch_size: 128\nclip_c: 0.9169\n")


def test_locked_settings_read_both_files(tmp_path):
    write_configs(tmp_path)
    s = locked_settings(tmp_path)
    assert s["batch_size"] == 128 and s["clip_c"] == pytest.approx(0.9169)
    assert s["T_pc"] == 200 and s["T_nudge"] == {0.01: 200, 0.1: 150}


def test_locked_settings_refuse_a_different_activation(tmp_path):
    write_configs(tmp_path, activation="relu")
    with pytest.raises(RuntimeError):
        locked_settings(tmp_path)


def test_stage_a_has_every_row_rate_and_seed_with_the_locked_settings():
    cfgs = stage_a_configs(LOCKED)
    assert len(cfgs) == 8 * 3 * 3
    assert len({c.name for c in cfgs}) == len(cfgs)
    assert all(c.batch_size == 128 and c.clip_c == 0.9 and c.T_pc == 200 for c in cfgs)
    assert all(c.T_lam == 200 for c in cfgs if c.method == "nudge")
    assert {row_label(vars(c)) for c in cfgs} == {label for label, _ in ROWS}


def test_row_label_refuses_a_run_outside_the_table():
    with pytest.raises(ValueError):
        row_label({"method": "blend", "beta": 0.75, "lam": None})


def fake(method, alpha, seed, ce, acc=0.9, beta=None, lam=None, failed=False):
    return {"config": {"method": method, "beta": beta, "lam": lam, "alpha": alpha, "seed": seed},
            "final": None if failed else {"cross_entropy": ce, "accuracy": acc},
            "status": "numerical_failure" if failed else "stable",
            "convergence_failures": 0, "convergence_checks": 21}


def test_summary_picks_the_best_rate_and_reports_every_seed():
    results = [
        fake("bp", 0.1, 0, 0.40), fake("bp", 0.1, 1, 0.42),
        fake("bp", 0.3, 0, 0.30, acc=0.91), fake("bp", 0.3, 1, 0.34, acc=0.89),
        fake("pc", 0.1, 0, 0.36), fake("pc", 0.1, 1, 0.38),
        fake("pc", 0.3, 0, 0.35), fake("pc", 0.3, 1, 0.0, failed=True),
    ]
    mentor = {"BP": {"accuracy": [90.59, 0.61], "cross_entropy": [0.328, 0.016]}}
    rows = {r["row"]: r for r in summarize_stage_a(results, mentor)}
    bp = rows["BP"]
    assert bp["chosen_lr"] == 0.3 and bp["ce_by_seed"] == [0.30, 0.34]
    assert bp["ce_mean"] == pytest.approx(0.32) and bp["ce_sd"] == pytest.approx(math.sqrt(0.0008))
    assert bp["accuracy_mean"] == pytest.approx(90.0)
    assert bp["ce_diff"] == pytest.approx(0.32 - 0.328)
    pc = rows["Standard PC"]
    assert pc["chosen_lr"] == 0.1  # the failed run makes 0.3 count as infinite loss
    assert "ce_diff" not in pc