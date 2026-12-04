"""Common detector interface.

Every model (closed-set YOLO, YOLO-World, OWLv2, Grounding DINO) is wrapped behind the
same contract so that evaluation, robustness and benchmarking code never needs to know
which model it is talking to:

    detector.predict(image_rgb_uint8, vocabulary) -> Detections

Conventions (enforced everywhere in the project):
  * input images are RGB, uint8, shape (H, W, 3)
  * boxes are absolute pixel coordinates in the ORIGINAL image, format xyxy, float32
  * labels are integer indices into the vocabulary list passed to predict()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) float32, xyxy, pixels
    scores: np.ndarray  # (N,) float32
    labels: np.ndarray  # (N,) int64, index into vocabulary

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.labels = np.asarray(self.labels, dtype=np.int64).reshape(-1)
        n = len(self.scores)
        if not (len(self.boxes) == n == len(self.labels)):
            raise ValueError(
                f"Inconsistent lengths: boxes={len(self.boxes)} scores={n} labels={len(self.labels)}"
            )

    def __len__(self) -> int:
        return len(self.scores)

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0))

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.boxes[mask], self.scores[mask], self.labels[mask])

    def sorted(self) -> "Detections":
        order = np.argsort(-self.scores, kind="stable")
        return Detections(self.boxes[order], self.scores[order], self.labels[order])


@dataclass
class DetectorConfig:
    """Fields shared by all detectors. Model-specific options live in `extra`."""

    name: str
    weights: str
    device: str = "cuda"
    dtype: str = "float32"  # "float32" | "float16"
    score_threshold: float = 0.0  # keep low for mAP evaluation; raise for visualisation
    max_detections: int = 300  # COCO/LVIS evaluation caps at 100/300 per image
    extra: dict = field(default_factory=dict)


class Detector(ABC):
    """Abstract open-vocabulary detector."""

    #: False for closed-set models: they can only detect classes they were trained on.
    open_vocabulary: bool = True

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.torch_dtype = {"float32": torch.float32, "float16": torch.float16}[cfg.dtype]
        if self.device.type == "cpu" and self.torch_dtype == torch.float16:
            raise ValueError("float16 inference requires a CUDA device")

    @abstractmethod
    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        """Detect objects of the given vocabulary in one RGB uint8 image."""

    def num_parameters(self) -> int:
        model = getattr(self, "model", None)
        if isinstance(model, torch.nn.Module):
            return sum(p.numel() for p in model.parameters())
        return -1

    @staticmethod
    def check_image(image: np.ndarray) -> None:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Expected RGB uint8 (H, W, 3), got {image.dtype} {image.shape}")
