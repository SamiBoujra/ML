"""Evaluate one or more detectors on a dataset.

    python scripts/evaluate.py --dataset coco_val2017 --models yolo11s gdino_tiny
    python scripts/evaluate.py --dataset coco_val2017 --models owlv2_base --limit 500

Outputs, per (dataset, model):  outputs/eval/<dataset>/<model>/
    detections.json   raw COCO-format detections (re-evaluable without re-running)
    timings.npy       per-image predict() time in ms
    metrics.json      metrics + full config + environment (provenance)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from ovdbench.config import load_model_configs, load_yaml
from ovdbench.data import build_dataset
from ovdbench.detectors import build_detector
from ovdbench.eval import evaluate_coco, evaluate_lvis, run_inference
from ovdbench.utils.logging import environment_info, setup_logging

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("evaluate")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N images (by id)")
    p.add_argument("--reuse", action="store_true", help="re-evaluate existing detections.json without inference")
    p.add_argument("--fixed-threshold", type=float, default=0.3)
    p.add_argument("--model-config", default=str(ROOT / "configs" / "models.yaml"))
    p.add_argument("--dataset-config", default=str(ROOT / "configs" / "datasets.yaml"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    args = p.parse_args()

    setup_logging()
    ds_cfg = dict(load_yaml(args.dataset_config)["datasets"][args.dataset])
    if args.limit:
        ds_cfg["max_images"] = args.limit
    dataset = build_dataset(ds_cfg, ROOT)
    missing = dataset.missing_images()
    if missing:
        sys.exit(f"{len(missing)} images missing (e.g. id {missing[0]}). Run scripts/download_data.py first.")

    model_cfgs = load_model_configs(args.model_config)
    tag = args.dataset + (f"_first{args.limit}" if args.limit else "")
    summary_rows = []
    for key in args.models:
        out_dir = Path(args.out) / tag / key
        out_dir.mkdir(parents=True, exist_ok=True)
        det_file = out_dir / "detections.json"

        if args.reuse and det_file.exists():
            results = json.loads(det_file.read_text())
            times = np.load(out_dir / "timings.npy") if (out_dir / "timings.npy").exists() else np.array([])
        else:
            detector = build_detector(model_cfgs[key])
            results, times = run_inference(detector, dataset)
            det_file.write_text(json.dumps(results))
            np.save(out_dir / "timings.npy", times)
            del detector
            torch.cuda.empty_cache()

        if dataset.evaluator == "lvis":
            metrics = evaluate_lvis(dataset.annotation_file, results, dataset.image_ids)
        else:
            metrics = evaluate_coco(dataset.annotation_file, results, dataset.image_ids,
                                    groups=dataset.groups, fixed_threshold=args.fixed_threshold)
            log.info("\n%s", metrics.pop("summary_text"))

        metrics["timing_ms"] = {
            "median": float(np.median(times[1:])) if len(times) > 1 else None,
            "p90": float(np.percentile(times[1:], 90)) if len(times) > 1 else None,
            "note": "by-product of evaluation run, not a controlled latency benchmark",
        }
        metrics["provenance"] = {
            "model_config": dataclasses.asdict(model_cfgs[key]),
            "dataset_config": ds_cfg,
            "num_images": len(dataset),
            "vocabulary_size": len(dataset.vocabulary),
            "name_cleaning": "underscores -> spaces",
            "environment": environment_info(),
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        o = metrics["overall"]
        row = {"model": key, "AP": o["AP"], "AP50": o["AP50"]}
        for g, v in metrics.get("groups", {}).items():
            row[f"AP_{g}"] = v["AP"]
        for k in ("APr", "APc", "APf"):
            if k in o:
                row[k] = o[k]
        op = metrics.get("operating_point", {}).get("best_f1")
        if op:
            row.update(P=op["precision"], R=op["recall"], FPPI=op["false_positives_per_image"])
        row["ms"] = metrics["timing_ms"]["median"]
        summary_rows.append(row)

    log.info("Summary (%s):", tag)
    for r in summary_rows:
        log.info("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
