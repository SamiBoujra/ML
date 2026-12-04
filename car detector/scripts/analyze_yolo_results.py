"""Break down a model's Stanford Cars test results by brand, country and body type,
and list the most frequent confusions.

    python scripts/analyze_yolo_results.py --model yolo11s_cars

Reads outputs/eval/stanford_cars_test/<model>/{metrics.json,detections.json}
Writes outputs/cars/results_<model>.json and prints the tables.

Each test image contains exactly one car, so we can also score the detector as a
classifier: top-1 = class of the highest-scoring box; top-5 = the 5 best distinct classes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11s_cars")
    a = p.parse_args()
    run = ROOT / "outputs" / "eval" / "stanford_cars_test" / a.model
    metrics = json.loads((run / "metrics.json").read_text())
    dets = json.loads((run / "detections.json").read_text())
    coco = json.loads((ROOT / "data" / "stanford_cars" / "annotations" / "test.json").read_text(encoding="utf-8"))
    cats = pd.DataFrame(coco["categories"]).set_index("id")
    gt = {an["image_id"]: an["category_id"] for an in coco["annotations"]}

    # ---- classification view: top-1 / top-5 -------------------------------------------------
    by_img: dict[int, list] = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append((d["score"], d["category_id"]))
    rows = []
    for img_id, true_cls in gt.items():
        ranked, seen = [], set()
        for s, c in sorted(by_img.get(img_id, []), reverse=True):
            if c not in seen:
                seen.add(c)
                ranked.append(c)
        pred = ranked[0] if ranked else None
        rows.append({"image_id": img_id, "true": true_cls, "pred": pred,
                     "top1": pred == true_cls, "top5": true_cls in ranked[:5],
                     "no_detection": pred is None})
    cls = pd.DataFrame(rows)
    for lvl in ("make", "country", "body_coarse"):
        cls[f"true_{lvl}"] = cls.true.map(cats[lvl])
        cls[f"pred_{lvl}"] = cls.pred.map(cats[lvl])
    cls["make_correct"] = cls.true_make == cls.pred_make

    summary = {
        "AP": metrics["overall"]["AP"], "AP50": metrics["overall"]["AP50"], "AP75": metrics["overall"]["AP75"],
        "top1_accuracy": cls.top1.mean(), "top5_accuracy": cls.top5.mean(),
        "brand_accuracy": cls.make_correct.mean(), "images_without_detection": int(cls.no_detection.sum()),
        "best_f1_point": metrics["operating_point"]["best_f1"], "median_ms": metrics["timing_ms"]["median"],
        "num_images": len(cls),
    }
    print("=== Summary"); print(json.dumps(summary, indent=2))

    # ---- AP per group (mean of per-class AP) ---------------------------------------------------
    per_class = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    per_class.index = per_class.index.astype(int)
    per_class = per_class.join(cats[["name", "make", "country", "body_coarse", "year"]])
    acc = cls.groupby("true").top1.mean().rename("top1")
    per_class = per_class.join(acc)

    def group(col: str) -> pd.DataFrame:
        g = per_class.groupby(col).agg(classes=("AP", "size"), AP=("AP", "mean"), top1=("top1", "mean"))
        return (g.sort_values("AP", ascending=False) * [1, 100, 100]).round(1)

    tables = {k: group(k) for k in ("country", "body_coarse", "make")}
    for k, t in tables.items():
        print(f"\n=== by {k}\n{t.to_string()}")

    worst = (per_class.sort_values("AP").head(10)[["name", "AP", "top1"]] * [1, 100, 100]).round(1)
    print("\n=== 10 weakest classes\n" + worst.to_string(index=False))

    wrong = cls[~cls.top1 & ~cls.no_detection]
    conf = (wrong.groupby(["true", "pred"]).size().rename("count").reset_index()
            .sort_values("count", ascending=False).head(15))
    conf["true"] = conf.true.map(cats["name"])
    conf["pred"] = conf.pred.map(cats["name"])
    print("\n=== Most frequent confusions (true -> predicted)\n" + conf.to_string(index=False))
    same_family = (wrong.true.map(cats["make"] + "|" + cats["model_family"])
                   == wrong.pred.map(cats["make"] + "|" + cats["model_family"])).mean()
    print(f"\nShare of top-1 errors inside the same make + model family: {same_family:.1%}")
    print(f"Share of top-1 errors with the right brand: {(wrong.true_make == wrong.pred_make).mean():.1%}")

    out = {"summary": summary,
           "errors_same_family_share": same_family,
           "errors_same_brand_share": float((wrong.true_make == wrong.pred_make).mean()),
           "by_country": tables["country"].reset_index().to_dict("records"),
           "by_body": tables["body_coarse"].reset_index().to_dict("records"),
           "by_make": tables["make"].reset_index().to_dict("records"),
           "weakest_classes": worst.to_dict("records"),
           "top_confusions": conf.to_dict("records")}
    (ROOT / "outputs" / "cars").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "cars" / f"results_{a.model}.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
