"""COCO-format dataset (Stanford Cars converted by scripts/prepare_dataset.py).

Exposes:
  * `image_ids`             ordered list of image ids to evaluate
  * `vocabulary`            class names, sorted by category id
  * `category_ids`          vocabulary index -> dataset category id
  * `load_image(image_id)`  RGB uint8 array
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class CocoFormatDataset:
    name: str
    annotation_file: Path
    image_root: Path
    max_images: int | None = None

    def __post_init__(self) -> None:
        self.annotation_file = Path(self.annotation_file)
        self.image_root = Path(self.image_root)
        data = json.loads(self.annotation_file.read_text(encoding="utf-8"))
        cats = sorted(data["categories"], key=lambda c: c["id"])
        self.category_ids: list[int] = [c["id"] for c in cats]
        self.vocabulary: list[str] = [" ".join(c["name"].split()) for c in cats]
        self._images = {img["id"]: img for img in data["images"]}
        ids = sorted(self._images)
        if self.max_images is not None:
            ids = ids[: self.max_images]  # deterministic subset: lowest ids
        self.image_ids: list[int] = ids
        log.info("%s: %d images, %d classes, %d annotations",
                 self.name, len(self.image_ids), len(self.vocabulary), len(data.get("annotations", [])))

    def __len__(self) -> int:
        return len(self.image_ids)

    def image_path(self, image_id: int) -> Path:
        return self.image_root / self._images[image_id]["file_name"]

    def missing_images(self) -> list[int]:
        return [i for i in self.image_ids if not self.image_path(i).exists()]

    def load_image(self, image_id: int) -> np.ndarray:
        path = self.image_path(image_id)
        # imdecode(fromfile) instead of imread: works with non-ASCII Windows paths
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Could not decode {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
