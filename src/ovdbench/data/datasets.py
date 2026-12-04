"""COCO-format datasets (COCO, LVIS, and later Stanford Cars converted to COCO format).

A dataset exposes:
  * `image_ids`                      – ordered list of image ids to evaluate
  * `vocabulary`                     – class names, in the order given to detectors
  * `category_ids`                   – vocabulary index -> dataset category id
  * `groups`                         – named subsets of category ids (e.g. base/novel, r/c/f)
  * `load_image(image_id)`           – RGB uint8 array

Annotations are read with plain `json` so that the same class serves COCO and LVIS
(the evaluators — pycocotools / lvis — reload the file themselves).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .splits import OV_COCO_BASE, OV_COCO_NOVEL

log = logging.getLogger(__name__)


def clean_class_name(name: str) -> str:
    """LVIS names look like 'bow_(weapon)', 'aerosol_can'. Detectors receive natural text.

    We only replace underscores; parenthesised disambiguations are kept because they
    carry meaning ('bow (weapon)' vs 'bow (decorative ribbons)'). This choice affects
    results and is recorded in every metrics file via `name_cleaning`.
    """
    return " ".join(name.replace("_", " ").split())


@dataclass
class CocoFormatDataset:
    name: str
    annotation_file: Path
    image_roots: list[Path]  # searched in order (LVIS mixes COCO train2017 and val2017 images)
    evaluator: str = "coco"  # "coco" (pycocotools) | "lvis" (federated LVIS evaluation)
    max_images: int | None = None
    coco_split: str | None = None  # keep only images whose coco_url is in this COCO split
    groups: dict[str, set[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.annotation_file = Path(self.annotation_file)
        self.image_roots = [Path(p) for p in self.image_roots]
        with open(self.annotation_file, encoding="utf-8") as f:
            data = json.load(f)
        cats = sorted(data["categories"], key=lambda c: c["id"])
        self.category_ids: list[int] = [c["id"] for c in cats]
        self.raw_names: list[str] = [c["name"] for c in cats]
        self.vocabulary: list[str] = [clean_class_name(n) for n in self.raw_names]

        self._images = {img["id"]: img for img in data["images"]}
        ids = sorted(self._images)
        if self.coco_split:
            ids = [i for i in ids if f"/{self.coco_split}/" in self._images[i].get("coco_url", "")]
        if self.max_images is not None:
            ids = ids[: self.max_images]  # deterministic subset: lowest ids
        self.image_ids: list[int] = ids
        self.num_annotations = len(data.get("annotations", []))

        if self.evaluator == "lvis" and not self.groups:
            # LVIS frequency groups: r (1-10 training images), c (11-100), f (>100)
            for freq in ("r", "c", "f"):
                self.groups[freq] = {c["id"] for c in cats if c.get("frequency") == freq}
        log.info("%s: %d images, %d categories, %d annotations",
                 self.name, len(self.image_ids), len(self.vocabulary), self.num_annotations)

    def __len__(self) -> int:
        return len(self.image_ids)

    def image_path(self, image_id: int) -> Path:
        info = self._images[image_id]
        # COCO uses file_name; LVIS only gives coco_url (.../train2017/000000xxx.jpg)
        file_name = info.get("file_name") or info["coco_url"].split("/")[-1]
        for root in self.image_roots:
            p = root / file_name
            if p.exists():
                return p
        raise FileNotFoundError(f"Image {file_name} not found in {[str(r) for r in self.image_roots]}")

    def missing_images(self) -> list[int]:
        missing = []
        for i in self.image_ids:
            try:
                self.image_path(i)
            except FileNotFoundError:
                missing.append(i)
        return missing

    def image_url(self, image_id: int) -> str:
        return self._images[image_id]["coco_url"]

    def load_image(self, image_id: int) -> np.ndarray:
        path = self.image_path(image_id)
        # imdecode(fromfile) instead of imread: robust to non-ASCII Windows paths
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Could not decode {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_dataset(cfg: dict, root: Path) -> CocoFormatDataset:
    """Build from a configs/datasets.yaml entry; relative paths are resolved from `root`."""
    ds = CocoFormatDataset(
        name=cfg["name"],
        annotation_file=root / cfg["annotation_file"],
        image_roots=[root / p for p in cfg["image_roots"]],
        evaluator=cfg.get("evaluator", "coco"),
        max_images=cfg.get("max_images"),
        coco_split=cfg.get("coco_split"),
    )
    if cfg.get("split") == "ov_coco":
        name_to_id = dict(zip(ds.raw_names, ds.category_ids))
        ds.groups = {
            "base": {name_to_id[n] for n in OV_COCO_BASE},
            "novel": {name_to_id[n] for n in OV_COCO_NOVEL},
        }
    return ds
