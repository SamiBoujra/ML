"""Detection metrics on top of the official COCO evaluator (pycocotools).

AP is never re-implemented: our code only aggregates COCOeval's outputs (per-class AP)
and adds operating-point metrics (precision, recall, false positives per image), reported
  * at a fixed score threshold, and
  * at the threshold that maximises F1.
"""

from __future__ import annotations

import contextlib
import io
import logging
from typing import Sequence

import numpy as np

from .detector import Detections

log = logging.getLogger(__name__)

COCO_STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


def to_coco_results(det: Detections, image_id: int, category_ids: Sequence[int]) -> list[dict]:
    """Detections -> COCO results format (bbox as [x, y, w, h])."""
    out = []
    for (x0, y0, x1, y1), s, l in zip(det.boxes.tolist(), det.scores.tolist(), det.labels.tolist()):
        out.append({
            "image_id": int(image_id),
            "category_id": int(category_ids[l]),
            "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
            "score": round(float(s), 5),
        })
    return out


def evaluate_coco(
    annotation_file: str,
    results: list[dict],
    image_ids: Sequence[int],
    fixed_threshold: float = 0.3,
) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_file))
        if not results:
            log.warning("No detections: all metrics are 0")
            return {"overall": {k: 0.0 for k in COCO_STAT_NAMES}}
        dt = gt.loadRes(results)
        E = COCOeval(gt, dt, iouType="bbox")
        E.params.imgIds = list(image_ids)
        E.evaluate()
        E.accumulate()
        summary = io.StringIO()
        with contextlib.redirect_stdout(summary):
            E.summarize()

    metrics: dict = {"overall": {k: float(v) for k, v in zip(COCO_STAT_NAMES, E.stats)}}
    per_class = per_class_ap(E)
    metrics["per_class"] = per_class
    metrics["operating_point"] = operating_point_metrics(E, len(image_ids), fixed_threshold)
    metrics["summary_text"] = summary.getvalue()
    return metrics


def per_class_ap(E) -> dict[int, dict]:
    """AP@[.5:.95] and AP50 per category, area='all', maxDets=100.

    E.eval['precision'] has shape (T IoU thresholds, R=101 recall points, K classes,
    A area ranges, M maxDets); -1 marks classes without ground truth.
    """
    prec = E.eval["precision"][:, :, :, 0, -1]
    out = {}
    for k, cat_id in enumerate(E.params.catIds):
        p = prec[:, :, k]
        if (p > -1).sum() == 0:
            continue  # class absent from the evaluated images
        ap = float(np.mean(p[p > -1]))
        p50 = p[0]
        ap50 = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float("nan")
        out[int(cat_id)] = {"AP": ap, "AP50": ap50}
    return out



def operating_point_metrics(E, num_images: int, fixed_threshold: float, iou_index: int = 0) -> dict:
    """Precision / recall / FPPI at IoU=0.5 (iou_index 0), area=all, maxDets=100.

    Uses COCOeval's own matching (E.evalImgs), so TP/FP decisions are identical to
    those underlying AP - including crowd regions (ignored, neither TP nor FP).
    """
    max_det = E.params.maxDets[-1]
    all_range = E.params.areaRng[0]
    scores, is_tp, num_gt = [], [], 0
    for e in E.evalImgs:
        if e is None or e["aRng"] != all_range or e["maxDet"] != max_det:
            continue
        num_gt += int(np.sum(np.asarray(e["gtIgnore"]) == 0))
        if len(e["dtIds"]) == 0:
            continue
        matched = np.asarray(e["dtMatches"])[iou_index] > 0
        ignored = np.asarray(e["dtIgnore"])[iou_index].astype(bool)
        scores.append(np.asarray(e["dtScores"])[~ignored])
        is_tp.append(matched[~ignored])
    if not scores or num_gt == 0:
        return {}
    scores = np.concatenate(scores)
    is_tp = np.concatenate(is_tp)
    order = np.argsort(-scores, kind="stable")
    scores, is_tp = scores[order], is_tp[order]
    tp = np.cumsum(is_tp)
    fp = np.cumsum(~is_tp)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / num_gt
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    def at(i: int, thr: float) -> dict:
        return {
            "threshold": float(thr),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "false_positives_per_image": float(fp[i] / num_images),
        }

    n_fixed = int(np.searchsorted(-scores, -fixed_threshold, side="right"))  # dets with score >= thr
    fixed = at(n_fixed - 1, fixed_threshold) if n_fixed > 0 else {"threshold": fixed_threshold, "precision": 0.0,
                                                                   "recall": 0.0, "f1": 0.0,
                                                                   "false_positives_per_image": 0.0}
    best = int(np.argmax(f1))
    return {"iou": float(E.params.iouThrs[iou_index]), "num_gt": num_gt,
            "fixed": fixed, "best_f1": at(best, scores[best])}
