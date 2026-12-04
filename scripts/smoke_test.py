"""Smoke test: load each model, run it on one COCO image, report detections,
latency and peak GPU memory, and save a visualisation.

This is NOT a benchmark (one image, no controlled protocol). Its only purpose is to
verify that every wrapper produces sensible boxes in the right coordinate frame.

    python scripts/smoke_test.py --models yolo11s owlv2_base gdino_tiny
"""

from __future__ import annotations

import argparse
import logging
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from ovdbench.config import load_model_configs
from ovdbench.detectors import build_detector
from ovdbench.utils.logging import environment_info, setup_logging

log = logging.getLogger("smoke")
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats, two remotes, couch
SAMPLE_PATH = ROOT / "data" / "samples" / "000000039769.jpg"


def load_sample() -> np.ndarray:
    if not SAMPLE_PATH.exists():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SAMPLE_URL, SAMPLE_PATH)
    bgr = cv2.imread(str(SAMPLE_PATH), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def draw(image: np.ndarray, det, vocabulary, min_score: float) -> np.ndarray:
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for box, score, label in zip(det.boxes, det.scores, det.labels):
        if score < min_score:
            continue
        x0, y0, x1, y1 = box.astype(int)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(out, f"{vocabulary[label]} {score:.2f}", (x0, max(y0 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--models", nargs="+", default=["yolo11s", "yolo_world_s", "owlv2_base", "gdino_tiny"])
    p.add_argument("--vocab", nargs="+", default=["cat", "remote control", "couch", "dog"])
    p.add_argument("--show-threshold", type=float, default=0.3)
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()

    setup_logging()
    log.info("Environment: %s", environment_info())
    configs = load_model_configs(args.config)
    image = load_sample()
    out_dir = ROOT / "outputs" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = args.vocab
    for key in args.models:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        detector = build_detector(configs[key])
        # YOLO's COCO class is "remote"; the alias keeps the vocabulary identical across models.
        if key.startswith("yolo1"):
            detector.aliases["remote control"] = "remote"

        for _ in range(3):  # warm-up: cuDNN autotuning, lazy init, vocabulary caching
            det = detector.predict(image, vocab)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.runs):
            det = detector.predict(image, vocab)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0) / args.runs
        peak = torch.cuda.max_memory_allocated() / 1024**2

        shown = det.filter(det.scores >= args.show_threshold)
        log.info("%-14s params=%6.1fM  latency=%7.1f ms  peak_mem=%6.0f MiB  dets>=%.2f: %d",
                 key, detector.num_parameters() / 1e6, ms, peak, args.show_threshold, len(shown))
        for b, s, l in zip(shown.boxes, shown.scores, shown.labels):
            log.info("    %-15s %.3f  [%s]", vocab[l], s, ", ".join(f"{v:.0f}" for v in b))
        cv2.imwrite(str(out_dir / f"{key}.jpg"), draw(image, det, vocab, args.show_threshold))
        del detector
    log.info("Visualisations written to %s", out_dir)


if __name__ == "__main__":
    main()
