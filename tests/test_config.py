"""The configuration files agree with the code."""

from pathlib import Path

import yaml

from apc import model
from apc.nudge import NUDGE_LAMBDAS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_inference_config_matches_the_code():
    cfg = yaml.safe_load((CONFIGS / "inference.yaml").read_text())
    assert cfg["activation"] == model.ACTIVATION
    assert set(NUDGE_LAMBDAS) <= set(cfg["T_nudge"])
    assert cfg["T_nudge"][1.0] == cfg["T_pc"]