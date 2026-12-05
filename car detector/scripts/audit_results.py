"""Phase 0 audit of the reported results, from the saved predictions only (no model is run).

Run: python scripts/audit_results.py   (after audit_dataset.py)
Writes: results/audit/results_audit.json

Checks
  1. recompute the reported top-1 / top-5 / brand accuracy of YOLO and ViT from the raw prediction files
  2. 95 % confidence intervals: Wilson interval per accuracy, paired bootstrap for the YOLO - ViT difference
  3. exact McNemar test (binomial on the discordant pairs) next to the chi-square version
  4. how YOLO's "classification" is built: detections per image, images with fewer than 5 distinct classes
     (top-5 not defined the same way as for the ViT), localisation quality of the top box (IoU with GT)
  5. effect of the duplicated images found by audit_dataset.py (test images whose photo is also in train/val)
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# Settings
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
YOLO_DETS = ROOT / "outputs" / "eval" / "stanford_cars_test" / "yolo11s_cars" / "detections.json"
VIT_PRED = ROOT / "outputs" / "vit" / "vit_b16_384_improved" / "test_predictions.csv"
OUT = ROOT / "results" / "audit"
N_BOOT = 10_000
SEED = 0
# near-duplicate pairs (not byte-identical) confirmed as the same photo by visual inspection
# of results/audit/near_duplicates.csv; the other dHash matches were different photos
CONFIRMED_NEAR = {("train", "01179.jpg", "test", "01821.jpg"), ("train", "01937.jpg", "test", "01286.jpg"),
                  ("train", "02032.jpg", "test", "06963.jpg"), ("train", "03175.jpg", "train", "06072.jpg"),
                  ("train", "04248.jpg", "test", "01024.jpg"), ("train", "04323.jpg", "train", "07354.jpg"),
                  ("val", "01074.jpg", "test", "07627.jpg"), ("val", "06857.jpg", "test", "07826.jpg")}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: P(X <= min(b, c)) * 2, X ~ Binomial(b + c, 1/2)."""
    n, k = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def main() -> None:
    coco = json.loads((DATA / "annotations" / "test.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c for c in coco["categories"]}
    name_to_id = {c["name"]: c["id"] for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    gt = {a["image_id"]: a for a in coco["annotations"]}
    ids = sorted(gt)
    rep: dict = {}

    # YOLO: per-image detections
    dets = defaultdict(list)
    for d in json.loads(YOLO_DETS.read_text()):
        dets[d["image_id"]].append(d)
    y_top1, y_top5, y_brand, n_det, n_cls, top_iou, gt_iou_any = [], [], [], [], [], [], []
    y_pred = {}
    for i in ids:
        ds = sorted(dets[i], key=lambda d: -d["score"])
        ranked = list(dict.fromkeys(d["category_id"] for d in ds))
        t = gt[i]["category_id"]
        y_pred[files[i]] = ranked[0] if ranked else None
        y_top1.append(bool(ranked) and ranked[0] == t)
        y_top5.append(t in ranked[:5])
        y_brand.append(bool(ranked) and cats[ranked[0]]["make"] == cats[t]["make"])
        n_det.append(len(ds))
        n_cls.append(len(ranked))
        top_iou.append(iou(ds[0]["bbox"], gt[i]["bbox"]) if ds else 0.0)
    y_top1, top_iou = np.array(y_top1), np.array(top_iou)
    nd, nc = np.array(n_det), np.array(n_cls)
    rep["yolo"] = {
        "top1": float(y_top1.mean()), "top5": float(np.mean(y_top5)), "brand": float(np.mean(y_brand)),
        "detections_per_image": {"median": float(np.median(nd)), "p95": float(np.percentile(nd, 95)), "max": int(nd.max()),
                                 "images_with_0": int((nd == 0).sum())},
        "images_with_fewer_than_5_distinct_classes": int((nc < 5).sum()),
        "top_box_iou": {"median": float(np.median(top_iou)), "share_below_0.5": float((top_iou < 0.5).mean()),
                        "share_below_0.75": float((top_iou < 0.75).mean())},
        "top1_correct_but_iou_below_0.5": int((y_top1 & (top_iou < 0.5)).sum()),
        "top1_correct_and_iou_at_least_0.5": float((y_top1 & (top_iou >= 0.5)).mean()),
    }

    # ViT
    v_pred, v_top1, v_top5, v_brand = {}, [], [], []
    rows = {r["file"]: r for r in csv.DictReader(open(VIT_PRED, encoding="utf-8"))}
    for i in ids:
        r = rows[files[i]]
        t = cats[gt[i]["category_id"]]["name"]
        v_pred[files[i]] = name_to_id[r["pred"]]
        v_top1.append(r["pred"] == t)
        v_top5.append(t in r["top5"].split(" | "))
        v_brand.append(cats[name_to_id[r["pred"]]]["make"] == cats[gt[i]["category_id"]]["make"])
    v_top1 = np.array(v_top1)
    rep["vit"] = {"top1": float(v_top1.mean()), "top5": float(np.mean(v_top5)), "brand": float(np.mean(v_brand))}

    # intervals and tests
    n = len(ids)
    for k, arr in (("yolo", y_top1), ("vit", v_top1)):
        rep[k]["top1_wilson95"] = wilson(int(arr.sum()), n)
    rng = np.random.default_rng(SEED)
    diff = y_top1.astype(float) - v_top1.astype(float)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    b, c = int((y_top1 & ~v_top1).sum()), int((~y_top1 & v_top1).sum())
    rep["paired"] = {
        "top1_difference_yolo_minus_vit": float(diff.mean()),
        "bootstrap95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "discordant_only_yolo": b, "discordant_only_vit": c,
        "mcnemar_exact_p": mcnemar_exact(b, c),
        "mcnemar_chi2_cc": (abs(b - c) - 1) ** 2 / (b + c),
    }

    # duplicates: test images whose photo also appears in train/val
    split_files = json.loads((DATA / "yolo" / "splits.json").read_text())
    train_coco = json.loads((DATA / "annotations" / "train.json").read_text(encoding="utf-8"))
    tr_f = {im["id"]: im["file_name"] for im in train_coco["images"]}
    tr_label = {tr_f[a["image_id"]]: a["category_id"] for a in train_coco["annotations"]}
    test_label = {files[i]: gt[i]["category_id"] for i in ids}
    links = []   # (test_file, train_file)
    for r in csv.DictReader(open(OUT / "near_duplicates.csv", encoding="utf-8")):
        key = (r["split_a"], r["file_a"], r["split_b"], r["file_b"])
        if r["identical_bytes"] != "True" and key not in CONFIRMED_NEAR:
            continue
        sides = [(r["split_a"], r["file_a"]), (r["split_b"], r["file_b"])]
        t = [f for s, f in sides if s == "test"]
        o = [f for s, f in sides if s in ("train", "val")]
        if t and o:
            links.append((t[0], o[0]))
    affected = sorted({t for t, _ in links})
    conflicting = sorted({t for t, o in links if tr_label[o] != test_label[t]})
    pred_train_label = {"yolo": 0, "vit": 0}
    for t, o in links:
        if tr_label[o] != test_label[t]:
            pred_train_label["yolo"] += y_pred[t] == tr_label[o]
            pred_train_label["vit"] += v_pred[t] == tr_label[o]
    keep = np.array([files[i] not in set(affected) for i in ids])
    rep["duplicates_effect"] = {
        "test_images_with_same_photo_in_train_or_val": len(affected),
        "of_which_label_differs": len(conflicting),
        "wrong_predictions_equal_to_the_train_duplicate_label": pred_train_label,
        "top1_without_affected_images": {"yolo": float(y_top1[keep].mean()), "vit": float(v_top1[keep].mean()),
                                         "images": int(keep.sum())},
        "val_images_with_same_photo_in_train": "see dataset_audit.json (train-val pairs)",
        "affected_test_files": affected,
    }

    (OUT / "results_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items()}, indent=2)[:6000])


if __name__ == "__main__":
    main()
