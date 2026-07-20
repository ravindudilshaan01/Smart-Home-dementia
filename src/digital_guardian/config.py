"""Experiment configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from digital_guardian.persistence import PersistenceConfig

PERSISTENCE_CONFIGS = {
    "nocturnal": PersistenceConfig(0.70, 5, 2, 3, 0.00),
    "reduced_activity": PersistenceConfig(0.70, 7, 3, 4, 0.60),
    "meal": PersistenceConfig(0.75, 5, 2, 3, 0.70),
    "exit_door": PersistenceConfig(0.80, 7, 1, 2, 0.70),
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    return config
