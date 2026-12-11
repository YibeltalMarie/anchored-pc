"""Reading the locked settings from the configs folder.

inference.yaml holds what the Section 9.2 rule fixed and calibration.yaml
what the Section 8 calibration fixed. Every stage builds its runs from these,
so no locked number is typed twice.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from apc import model

# src/apc/config.py -> the repository root is two folders up from this file's folder
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(name: str, config_dir: Path = CONFIG_DIR) -> dict:
    return yaml.safe_load((Path(config_dir) / name).read_text())


def locked_settings(config_dir: Path = CONFIG_DIR) -> dict:
    """The settings every Stage A and Stage B run shares."""
    inference = load_yaml("inference.yaml", config_dir)
    calibration = load_yaml("calibration.yaml", config_dir)
    if inference["activation"] != model.ACTIVATION:
        raise RuntimeError(f"inference.yaml says {inference['activation']}, "
                           f"model uses {model.ACTIVATION}")
    return {
        "activation": inference["activation"],
        "eta": float(inference["eta"]),
        "T_pc": int(inference["T_pc"]),
        "T_nudge": {float(k): int(v) for k, v in inference["T_nudge"].items()},
        "batch_size": int(calibration["batch_size"]),
        "clip_c": float(calibration["clip_c"]),
    }