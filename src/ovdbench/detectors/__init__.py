"""Detector registry: build any detector from a YAML/dict config."""

from __future__ import annotations

from .base import Detections, Detector, DetectorConfig

_REGISTRY = {
    "yolo": ("ultralytics_detectors", "YoloDetector"),
    "yolo_world": ("ultralytics_detectors", "YoloWorldDetector"),
    "owlv2": ("hf_detectors", "Owlv2Detector"),
    "grounding_dino": ("hf_detectors", "GroundingDinoDetector"),
}


def build_detector(cfg: dict | DetectorConfig) -> Detector:
    """Lazy import so that e.g. unit tests don't need ultralytics installed."""
    if isinstance(cfg, dict):
        cfg = DetectorConfig(**cfg)
    family = cfg.extra.get("family", cfg.name)
    if family not in _REGISTRY:
        raise KeyError(f"Unknown detector family {family!r}; available: {sorted(_REGISTRY)}")
    module_name, class_name = _REGISTRY[family]
    import importlib

    module = importlib.import_module(f"{__name__}.{module_name}")
    return getattr(module, class_name)(cfg)


__all__ = ["Detections", "Detector", "DetectorConfig", "build_detector"]
