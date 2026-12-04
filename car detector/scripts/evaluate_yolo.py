"""Evaluate the fine-tuned YOLO11s on the Stanford Cars TEST split (COCO box AP + operating points).

HOW TO RUN: click "Run Python File" in VS Code. Settings are in the block below.
Run it once, after train_yolo.py; model selection was done on the validation split.

Outputs: outputs/eval/stanford_cars_test/<RUN_NAME>/
    detections.json   raw COCO-format detections (re-evaluable without re-running: REUSE = True)
    timings.npy       per-image predict() time in ms
    metrics.json      AP, per-class AP, operating points, settings + environment
Next step: analyze_yolo_results.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

from cardetector.dataset import CocoFormatDataset
from cardetector.detector import YoloDetector
from cardetector.env import environment_info, setup_logging
from cardetector.inference import run_inference
from cardetector.metrics import evaluate_coco

# ======================================================================================
# SETTINGS
# ======================================================================================
ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "yolo11s_cars"
WEIGHTS = ROOT / "outputs" / "train" / RUN_NAME / "weights" / "best.pt"
ANNOTATIONS = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
IMAGES = ROOT / "data" / "stanford_cars" / "images" / "test"
IMGSZ = 640
FIXED_THRESHOLD = 0.3   # score threshold for the "fixed" operating point
LIMIT = None            # e.g. 200 for a quick check on the first images
REUSE = False           # True: re-score an existing detections.json without running the model
# ======================================================================================

log = logging.getLogger("evaluate_yolo")


def main() -> None:
    setup_logging()
    dataset = CocoFormatDataset("stanford_cars_test", ANNOTATIONS, IMAGES, max_images=LIMIT)
    missing = dataset.missing_images()
    if missing:
        sys.exit(f"{len(missing)} images missing (e.g. id {missing[0]}). Run scripts/prepare_dataset.py first.")

    out_dir = ROOT / "outputs" / "eval" / ("stanford_cars_test" + (f"_first{LIMIT}" if LIMIT else "")) / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    det_file, time_file = out_dir / "detections.json", out_dir / "timings.npy"

    detector = None
    if REUSE and det_file.exists():
        results = json.loads(det_file.read_text())
        times = np.load(time_file) if time_file.exists() else np.array([])
    else:
        detector = YoloDetector(str(WEIGHTS), imgsz=IMGSZ)
        results, times = run_inference(detector, dataset)
        det_file.write_text(json.dumps(results))
        np.save(time_file, times)

    metrics = evaluate_coco(dataset.annotation_file, results, dataset.image_ids, fixed_threshold=FIXED_THRESHOLD)
    log.info("\n%s", metrics.pop("summary_text"))
    metrics["timing_ms"] = {
        "median": float(np.median(times[1:])) if len(times) > 1 else None,
        "p90": float(np.percentile(times[1:], 90)) if len(times) > 1 else None,
        "note": "by-product of evaluation run (batch 1, FP32, incl. pre-processing and NMS), not a controlled benchmark",
    }
    metrics["provenance"] = {
        "detector": detector.settings() if detector else {"weights": str(WEIGHTS), "imgsz": IMGSZ},
        "annotations": str(ANNOTATIONS.relative_to(ROOT)),
        "num_images": len(dataset),
        "environment": environment_info(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    o, op = metrics["overall"], metrics["operating_point"]["best_f1"]
    log.info("AP %.3f | AP50 %.3f | best-F1 point: P %.3f R %.3f | %.1f ms/img",
             o["AP"], o["AP50"], op["precision"], op["recall"], metrics["timing_ms"]["median"] or float("nan"))
    log.info("Written to %s", out_dir)


if __name__ == "__main__":
    main()
