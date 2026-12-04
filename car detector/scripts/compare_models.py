"""Compare the fine-tuned YOLO11s detector and the fine-tuned ViT classifier on Stanford Cars test.

HOW TO RUN: click "Run Python File" in VS Code (settings below), after train_yolo.py + evaluate.py
and train_vit.py have produced their outputs.

Both models are scored as classifiers on the same 8,000 test images (one car per image):
    YOLO top-1 = class of its highest-scoring box (no box = wrong)
    ViT  top-1 = argmax of the classifier
Then the per-image predictions are matched to see where the two models agree or disagree.

Writes results/comparison.md, results/comparison.json and results/val_curves.png.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

# ======================================================================================
# SETTINGS
# ======================================================================================
ROOT = Path(__file__).resolve().parents[1]
YOLO_RUN = "yolo11s_cars"
VIT_RUNS = ["vit_b16_cars", "vit_b16_384_improved"]   # the last one is used for the per-image comparison
OUT = ROOT / "results"
# ======================================================================================


def load_yolo(cats: dict, gt: dict, files: dict) -> dict[str, dict]:
    dets = json.loads((ROOT / "outputs/eval/stanford_cars_test" / YOLO_RUN / "detections.json").read_text())
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append((d["score"], d["category_id"]))
    out = {}
    for img_id, true_cls in gt.items():
        ranked, seen = [], set()
        for _, c in sorted(by_img.get(img_id, []), reverse=True):
            if c not in seen:
                seen.add(c)
                ranked.append(c)
        pred = cats[ranked[0]]["name"] if ranked else None
        out[files[img_id]] = {"true": cats[true_cls]["name"], "pred": pred,
                              "top5": [cats[c]["name"] for c in ranked[:5]]}
    return out


def load_vit(run: str) -> dict[str, dict]:
    with open(ROOT / "outputs/vit" / run / "test_predictions.csv", encoding="utf-8") as f:
        return {r["file"]: {"true": r["true"], "pred": r["pred"], "top5": r["top5"].split(" | ")}
                for r in csv.DictReader(f)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    coco = json.loads((ROOT / "data/stanford_cars/annotations/test.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c for c in coco["categories"]}
    make_of = {c["name"]: c["make"] for c in coco["categories"]}
    gt = {a["image_id"]: a["category_id"] for a in coco["annotations"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}

    yolo = load_yolo(cats, gt, files)
    vit = load_vit(VIT_RUNS[-1])
    assert set(yolo) == set(vit), "the two models were not evaluated on the same images"
    n = len(yolo)

    # ---- summary table -----------------------------------------------------------------
    yolo_res = json.loads((ROOT / "outputs/cars" / f"results_{YOLO_RUN}.json").read_text())["summary"]
    yolo_info = json.loads((ROOT / "outputs/train" / YOLO_RUN / "run_info.json").read_text())
    with open(ROOT / "outputs/train" / YOLO_RUN / "results.csv") as f:
        yolo_rows = list(csv.DictReader(f))
    rows = [{
        "model": f"YOLO11s detector ({yolo_info['train_args']['imgsz']} px)",
        "params_M": 9.50, "top1": yolo_res["top1_accuracy"], "top5": yolo_res["top5_accuracy"],
        "brand": yolo_res["brand_accuracy"], "box_AP": yolo_res["AP"], "ms": yolo_res["median_ms"],
        "train_h": float(yolo_rows[-1]["time"]) / 3600, "epochs": len(yolo_rows),
    }]
    for run in VIT_RUNS:
        m = json.loads((ROOT / "outputs/vit" / run / "test_metrics.json").read_text())
        rows.append({
            "model": f"ViT-B/16 classifier ({m['img_size']} px, {run})", "params_M": m["params_M"],
            "top1": m["test_top1"], "top5": m["test_top5"], "brand": m["test_brand_accuracy"],
            "box_AP": None, "ms": m["ms_per_image_batch1_median"], "train_h": m["train_hours"],
            "epochs": m["settings"]["EPOCHS"],
        })

    # ---- per-image agreement -------------------------------------------------------------
    both = only_yolo = only_vit = neither = same_wrong = 0
    brand_ok_when_wrong = {"yolo": 0, "vit": 0}
    wrong = {"yolo": 0, "vit": 0}
    for f, y in yolo.items():
        v = vit[f]
        yo, vo = y["pred"] == y["true"], v["pred"] == v["true"]
        both += yo and vo
        only_yolo += yo and not vo
        only_vit += vo and not yo
        neither += not yo and not vo
        same_wrong += (not yo and not vo and y["pred"] == v["pred"])
        for name, p, ok in (("yolo", y["pred"], yo), ("vit", v["pred"], vo)):
            if not ok:
                wrong[name] += 1
                brand_ok_when_wrong[name] += p is not None and make_of[p] == make_of[y["true"]]
    # McNemar test (with continuity correction) on the images where exactly one model is right
    b, c = only_yolo, only_vit
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = math.erfc(math.sqrt(chi2 / 2))
    agree = {
        "images": n, "both_correct": both, "only_yolo_correct": only_yolo,
        "only_vit_correct": only_vit, "both_wrong": neither, "both_wrong_same_class": same_wrong,
        "oracle_top1": (both + only_yolo + only_vit) / n,
        "yolo_errors_right_brand": brand_ok_when_wrong["yolo"] / wrong["yolo"],
        "vit_errors_right_brand": brand_ok_when_wrong["vit"] / wrong["vit"],
        "mcnemar_chi2": chi2, "mcnemar_p": p_value,
    }

    # ---- write ---------------------------------------------------------------------------
    (OUT / "comparison.json").write_text(json.dumps({"models": rows, "agreement": agree}, indent=2))
    pct = lambda x: f"{100 * x:.2f}"
    md = ["| model | params (M) | top-1 % | top-5 % | brand % | box AP | ms / image | train time (h) | epochs |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        ap = "-" if r["box_AP"] is None else f"{100 * r['box_AP']:.1f}"
        md.append(f"| {r['model']} | {r['params_M']:.1f} | {pct(r['top1'])} | {pct(r['top5'])} | "
                  f"{pct(r['brand'])} | {ap} | {r['ms']:.1f} | {r['train_h']:.2f} | {r['epochs']} |")
    md += ["", f"Per-image agreement (YOLO11s vs {VIT_RUNS[-1]}, {n} test images):", "",
           "| | images | share |", "|---|---:|---:|"]
    for k in ("both_correct", "only_yolo_correct", "only_vit_correct", "both_wrong", "both_wrong_same_class"):
        md.append(f"| {k.replace('_', ' ')} | {agree[k]} | {pct(agree[k] / n)} % |")
    md += ["", f"Oracle top-1 (at least one model right): {pct(agree['oracle_top1'])} %",
           f"Wrong predictions with the right brand: YOLO {pct(agree['yolo_errors_right_brand'])} %, "
           f"ViT {pct(agree['vit_errors_right_brand'])} %",
           f"McNemar test on top-1 (YOLO vs ViT): chi2 = {chi2:.2f}, p = {p_value:.4f}"]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # ---- validation curves ---------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for run, color in zip(VIT_RUNS, ("#9aa5b1", "#1f6feb")):
        with open(ROOT / "outputs/vit" / run / "history.csv") as f:
            h = list(csv.DictReader(f))
        ax.plot([int(r["epoch"]) for r in h], [100 * float(r["val_top1"]) for r in h],
                marker="o", ms=3, color=color, label=f"ViT {run} (val top-1)")
    ax.axhline(100 * rows[0]["top1"], color="#d1242f", ls="--", lw=1, label="YOLO11s (test top-1)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Stanford Cars: ViT validation top-1 per epoch")
    fig.tight_layout()
    fig.savefig(OUT / "val_curves.png", dpi=150)

    # ---- copy the small result files next to the comparison (outputs/ is not versioned) -------
    copies = {
        f"outputs/cars/results_{YOLO_RUN}.json": f"yolo/{YOLO_RUN}_test_results.json",
        f"outputs/train/{YOLO_RUN}/results.csv": f"yolo/{YOLO_RUN}_train_history.csv",
        f"outputs/train/{YOLO_RUN}/run_info.json": f"yolo/{YOLO_RUN}_run_info.json",
        f"outputs/train/{YOLO_RUN}/results.png": f"yolo/{YOLO_RUN}_train_curves.png",
        f"outputs/train/{YOLO_RUN}/confusion_matrix_normalized.png": f"yolo/{YOLO_RUN}_confusion_matrix.png",
        f"outputs/train/{YOLO_RUN}/val_batch0_pred.jpg": f"yolo/{YOLO_RUN}_val_predictions.jpg",
        "outputs/tables/coco_val2017.md": "coco_zero_shot/coco_val2017.md",
        "outputs/tables/coco_val2017.csv": "coco_zero_shot/coco_val2017.csv",
        "outputs/cars/summary.md": "dataset/stanford_cars_summary.md",
    }
    for run in VIT_RUNS:
        copies[f"outputs/vit/{run}/test_metrics.json"] = f"vit/{run}_test_metrics.json"
        copies[f"outputs/vit/{run}/history.csv"] = f"vit/{run}_history.csv"
    for src, dst in copies.items():
        if (ROOT / src).exists():
            (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, OUT / dst)
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
