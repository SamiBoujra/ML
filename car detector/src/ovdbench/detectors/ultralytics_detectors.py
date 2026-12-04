"""Ultralytics wrappers: closed-set YOLO and YOLO-World.

LICENSE WARNING: the `ultralytics` package and its weights are AGPL-3.0. A public
repository that imports it must itself be AGPL-compatible. Keep this in mind when you
choose the licence of the project.

Ultralytics interprets numpy arrays as BGR (OpenCV convention); our interface is RGB,
so we flip channels here. Forgetting this silently degrades accuracy (red/blue swap)
without raising any error.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from .base import Detections, Detector, DetectorConfig

log = logging.getLogger(__name__)


def _normalise(name: str) -> str:
    return " ".join(name.replace("_", " ").lower().split())


class _UltralyticsBase(Detector):
    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        self.imgsz: int = int(cfg.extra.get("imgsz", 640))
        self.nms_iou: float = float(cfg.extra.get("nms_iou", 0.7))
        # Ultralytics drops everything below `conf`; 0.001 is its own value for mAP evaluation.
        self.conf: float = max(cfg.score_threshold, 0.001)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.model.parameters())

    def _run(self, image: np.ndarray):
        self.check_image(image)
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        kwargs = {}
        if self.cfg.dtype == "float16":  # FP16 API is being renamed in ultralytics 8.4; revisit in Phase 6
            kwargs["half"] = True
        result = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.nms_iou,
            max_det=self.cfg.max_detections,
            device=self.device,
            verbose=False,
            **kwargs,
        )[0]
        b = result.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(np.int64)


class YoloDetector(_UltralyticsBase):
    """Closed-set YOLO trained on COCO: the closed-vocabulary reference.

    It can only output its 80 training classes. Requested vocabulary entries are
    matched to model classes by normalised name; unmatched vocabulary entries can never
    be detected (AP = 0 by construction), and model classes outside the vocabulary are
    discarded. `extra.name_aliases` maps vocabulary names to model names if they differ.
    """

    open_vocabulary = False

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        from ultralytics import YOLO

        self.model = YOLO(cfg.weights)
        self.aliases = {_normalise(k): _normalise(v) for k, v in cfg.extra.get("name_aliases", {}).items()}
        self.model_classes = {_normalise(n): i for i, n in self.model.names.items()}

    def class_mapping(self, vocabulary: Sequence[str]) -> dict[int, int]:
        """model class id -> vocabulary index."""
        mapping = {}
        for v_idx, name in enumerate(vocabulary):
            key = self.aliases.get(_normalise(name), _normalise(name))
            if key in self.model_classes:
                mapping[self.model_classes[key]] = v_idx
        return mapping

    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        mapping = self.class_mapping(vocabulary)
        boxes, scores, cls = self._run(image)
        keep = np.array([c in mapping for c in cls], dtype=bool)
        labels = np.array([mapping[c] for c in cls[keep]], dtype=np.int64)
        return Detections(boxes[keep], scores[keep], labels)


class YoloWorldDetector(_UltralyticsBase):
    """YOLO-World (Cheng et al., CVPR 2024).

    `set_classes` encodes the vocabulary with the CLIP text encoder once and stores the
    embeddings in the head ("offline vocabulary"): afterwards inference costs the same
    as a plain YOLO. Re-encoding happens only when the vocabulary changes.
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(cfg.weights)
        self._vocab: tuple[str, ...] | None = None

    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        vocab = tuple(vocabulary)
        if vocab != self._vocab:
            self.model.set_classes(list(vocab))
            self._vocab = vocab
        boxes, scores, cls = self._run(image)
        return Detections(boxes, scores, cls)
