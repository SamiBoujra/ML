"""YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import yaml

from .detectors.base import DetectorConfig

_COMMON = {"weights", "device", "dtype", "score_threshold", "max_detections"}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_configs(path: str | Path) -> dict[str, DetectorConfig]:
    """Parse configs/models.yaml.

    Each entry: `<key>: {family: ..., weights: ..., <common fields>, <model-specific>}`.
    Model-specific fields (and `family`) go into DetectorConfig.extra.
    """
    raw = load_yaml(path)
    defaults = raw.get("defaults", {})
    configs = {}
    for key, entry in raw["models"].items():
        merged = {**defaults, **entry}
        common = {k: merged.pop(k) for k in list(merged) if k in _COMMON}
        configs[key] = DetectorConfig(name=key, extra=merged, **common)
    return configs
