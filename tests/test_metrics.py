"""Metric tests on a tiny synthetic COCO file: known answers, no GPU, no downloads."""

import json

import numpy as np
import pytest

from ovdbench.data.splits import OV_COCO_BASE, OV_COCO_NOVEL
from ovdbench.detectors.base import Detections
from ovdbench.eval.metrics import evaluate_coco, to_coco_results


@pytest.fixture
def gt_file(tmp_path):
    gt = {
        "images": [{"id": 1, "width": 100, "height": 100, "file_name": "1.jpg"},
                   {"id": 2, "width": 100, "height": 100, "file_name": "2.jpg"}],
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [50, 50, 40, 40], "area": 1600, "iscrowd": 0},
        ],
    }
    p = tmp_path / "gt.json"
    p.write_text(json.dumps(gt))
    return p


def test_to_coco_results_converts_xyxy_to_xywh():
    det = Detections(np.array([[10, 20, 50, 80]]), np.array([0.9]), np.array([1]))
    r = to_coco_results(det, image_id=7, category_ids=[3, 5])
    assert r == [{"image_id": 7, "category_id": 5, "bbox": [10, 20, 40, 60], "score": 0.9}]


def test_perfect_detections_give_ap_1(gt_file):
    results = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},
        {"image_id": 2, "category_id": 2, "bbox": [50, 50, 40, 40], "score": 0.8},
    ]
    m = evaluate_coco(gt_file, results, [1, 2], groups={"novel": {2}})
    assert m["overall"]["AP"] == pytest.approx(1.0)
    assert m["groups"]["novel"]["AP"] == pytest.approx(1.0)
    op = m["operating_point"]["fixed"]
    assert op["precision"] == 1.0 and op["recall"] == 1.0 and op["false_positives_per_image"] == 0.0


def test_false_positive_and_threshold(gt_file):
    results = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "score": 0.9},   # TP
        {"image_id": 1, "category_id": 2, "bbox": [60, 60, 20, 20], "score": 0.5},   # FP (no dog on img 1)
        {"image_id": 2, "category_id": 2, "bbox": [50, 50, 40, 40], "score": 0.2},   # TP below 0.3
    ]
    m = evaluate_coco(gt_file, results, [1, 2], fixed_threshold=0.3)
    fixed = m["operating_point"]["fixed"]
    assert fixed["precision"] == pytest.approx(0.5)      # 1 TP, 1 FP above 0.3
    assert fixed["recall"] == pytest.approx(0.5)         # 1 of 2 GT
    assert fixed["false_positives_per_image"] == pytest.approx(0.5)
    assert m["per_class"][1]["AP"] == pytest.approx(1.0)
    assert m["per_class"][2]["AP"] < 1.0                  # FP ranked above the TP


def test_ov_coco_split_is_48_17_disjoint():
    assert len(OV_COCO_BASE) == 48 and len(OV_COCO_NOVEL) == 17
    assert not set(OV_COCO_BASE) & set(OV_COCO_NOVEL)
