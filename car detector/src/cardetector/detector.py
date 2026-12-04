"""YOLO detector wrapper used for evaluation.

Conventions:
  * input images are RGB, uint8, shape (H, W, 3)
  * boxes are absolute pixel coordinates in the original image, format xyxy, float32
  * labels are indices into the dataset vocabulary (class names sorted by category id)

Ultralytics interprets numpy arrays as BGR (OpenCV convention), so channels are flipped
here. Forgetting this silently degrades accuracy (red/blue swap) without raising any error.

Licence note: the `ultralytics` package and its weights are AGPL-3.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass
class Detections:
    boxes: np.ndarray   # (N, 4) float32, xyxy, pixels
    scores: np.ndarray  # (N,) float32
    labels: np.ndarray  # (N,) int64, index into the vocabulary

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


def _normalise(name: str) -> str:
    return " ".join(name.replace("_", " ").lower().split())


class YoloDetector:
    """Fine-tuned YOLO11 with evaluation settings.

    Settings:
      * `conf` 0.001: Ultralytics' own value for mAP evaluation (low scores are needed for the PR curve)
      * `nms_iou` 0.7, `max_det` 300, `imgsz` 640, FP32
    """

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.001, nms_iou: float = 0.7,
                 max_det: int = 300, device: str = "cuda") -> None:
        from ultralytics import YOLO

        self.name = str(weights)
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.nms_iou, self.max_det = imgsz, conf, nms_iou, max_det
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_classes = {_normalise(n): i for i, n in self.model.names.items()}

    def settings(self) -> dict:
        return {"weights": self.name, "imgsz": self.imgsz, "conf": self.conf, "nms_iou": self.nms_iou,
                "max_det": self.max_det, "device": str(self.device), "dtype": "float32"}

    def class_mapping(self, vocabulary: Sequence[str]) -> dict[int, int]:
        """model class id -> vocabulary index (matched by normalised name)."""
        mapping = {}
        for v_idx, name in enumerate(vocabulary):
            if _normalise(name) in self.model_classes:
                mapping[self.model_classes[_normalise(name)]] = v_idx
        return mapping

    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Expected RGB uint8 (H, W, 3), got {image.dtype} {image.shape}")
        mapping = self.class_mapping(vocabulary)
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, iou=self.nms_iou,
                               max_det=self.max_det, device=self.device, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(np.int64)
        keep = np.array([c in mapping for c in cls], dtype=bool)
        labels = np.array([mapping[c] for c in cls[keep]], dtype=np.int64)
        return Detections(boxes[keep], scores[keep], labels)
