"""The configuration files agree with the code."""

from pathlib import Path

import yaml
import pytest

from apc import model
from apc.nudge import NUDGE_LAMBDAS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_inference_config_matches_the_code():
    cfg = yaml.safe_load((CONFIGS / "inference.yaml").read_text())
    assert cfg["activation"] == model.ACTIVATION
    assert set(NUDGE_LAMBDAS) <= set(cfg["T_nudge"])
    assert cfg["T_nudge"][1.0] == cfg["T_pc"]



@pytest.mark.skipif(not (CONFIGS / "calibration.yaml").exists(),
                    reason="written after the calibration run")
def test_calibration_config_is_complete():
    cfg = yaml.safe_load((CONFIGS / "calibration.yaml").read_text())
    assert cfg["batch_size"] in (64, 128)
    assert isinstance(cfg["clip_c"], float) and cfg["clip_c"] > 0