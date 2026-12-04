"""Run a detector over a dataset and collect COCO-format results + per-image timings."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

import numpy as np
import torch
from tqdm import tqdm

from ..data.datasets import CocoFormatDataset
from ..detectors.base import Detector
from .metrics import to_coco_results

log = logging.getLogger(__name__)


def run_inference(
    detector: Detector,
    dataset: CocoFormatDataset,
    vocabulary: Sequence[str] | None = None,
    transform: Callable[[np.ndarray, int], np.ndarray] | None = None,
    num_prefetch_workers: int = 4,
) -> tuple[list[dict], np.ndarray]:
    """Returns (COCO results, per-image inference times in ms).

    * Image decoding (and the optional degradation `transform`, used in Phase 4) runs
      in background threads so the GPU is not waiting on JPEG decoding.
    * The timing covers ONLY detector.predict (pre-processing + forward + decoding),
      bracketed by cuda.synchronize(). It is a by-product; the controlled latency
      benchmark is a separate script (warm-up, fixed clocks, repeated runs).
    """
    vocabulary = list(vocabulary or dataset.vocabulary)
    category_ids = dataset.category_ids
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def load(image_id: int) -> np.ndarray:
        img = dataset.load_image(image_id)
        return transform(img, image_id) if transform else img

    results: list[dict] = []
    times = np.zeros(len(dataset.image_ids))
    with ThreadPoolExecutor(num_prefetch_workers) as pool:
        futures = pool.map(load, dataset.image_ids)  # ordered, bounded by executor queue
        for i, (image_id, image) in enumerate(
            tqdm(zip(dataset.image_ids, futures), total=len(dataset), desc=detector.cfg.name, mininterval=5)
        ):
            sync()
            t0 = time.perf_counter()
            det = detector.predict(image, vocabulary)
            sync()
            times[i] = 1000 * (time.perf_counter() - t0)
            results.extend(to_coco_results(det, image_id, category_ids))
    log.info("%s on %s: %d detections, median %.1f ms/img (first image incl. warm-up: %.0f ms)",
             detector.cfg.name, dataset.name, len(results), np.median(times), times[0])
    return results, times
