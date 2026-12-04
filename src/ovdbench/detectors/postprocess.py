"""Model-agnostic post-processing shared by the DETR-like detectors.

Fairness note: OWLv2 and Grounding DINO both output a dense score matrix
S ∈ [0,1]^{Q×C} (Q box proposals, C classes). We convert both to detections with the
SAME rule — global top-k over (query, class) pairs, as in the DETR/Deformable-DETR
COCO evaluation — so that differences in mAP come from the models, not from
inconsistent decoding. A box may therefore appear with several class labels, which is
legitimate for mAP (each class is evaluated independently).
"""

from __future__ import annotations

import numpy as np
import torch

from .base import Detections


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def topk_detections(
    scores: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    k: int,
    score_threshold: float = 0.0,
) -> Detections:
    """Select the k best (query, class) pairs.

    Args:
        scores: (Q, C) per-class probabilities.
        boxes_xyxy: (Q, 4) absolute pixel boxes, one per query.
        k: maximum number of detections returned.
        score_threshold: minimum score to keep.
    """
    if scores.ndim != 2 or boxes_xyxy.shape != (scores.shape[0], 4):
        raise ValueError(f"Bad shapes: scores {tuple(scores.shape)}, boxes {tuple(boxes_xyxy.shape)}")
    num_queries, num_classes = scores.shape
    flat = scores.float().flatten()
    k = min(k, flat.numel())
    if k == 0:
        return Detections.empty()
    top_scores, top_idx = flat.topk(k)
    query_idx = top_idx // num_classes
    class_idx = top_idx % num_classes
    keep = top_scores > score_threshold
    return Detections(
        boxes=boxes_xyxy[query_idx[keep]].float().cpu().numpy(),
        scores=top_scores[keep].cpu().numpy(),
        labels=class_idx[keep].cpu().numpy(),
    )


def clip_boxes(det: Detections, height: int, width: int) -> Detections:
    b = det.boxes.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return Detections(b, det.scores, det.labels)
