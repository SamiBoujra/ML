"""Make the result figures shown in the README (results/figures/*.png).

HOW TO RUN: click "Run Python File" in VS Code, after compare_models.py.

Figures
    model_comparison.png     top-1 / top-5 / brand accuracy of the three models
    agreement.png            the 8,000 test images split by which model is right
    training_curves.png      YOLO and ViT learning curves
    accuracy_by_brand.png    top-1 accuracy per brand, YOLO vs ViT
    examples.png             test images with the predictions of both models

Colour code, identical in every figure and in the app: YOLO = blue, ViT = teal,
ViT baseline = grey.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# ======================================================================================
# SETTINGS
# ======================================================================================
ROOT = Path(__file__).resolve().parents[1]
YOLO_RUN = "yolo11s_cars"
VIT_BASE, VIT_RUN = "vit_b16_cars", "vit_b16_384_improved"
OUT = ROOT / "results" / "figures"
EXAMPLES_PER_ROW = 4
SEED = 0
DPI = 150
# ======================================================================================

YOLO_C, VIT_C, BASE_C = "#257de0", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OK_C, BAD_C = "#008a17", "#d03b3b"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------------- data
def load() -> dict:
    coco = json.loads((ROOT / "data/stanford_cars/annotations/test.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c for c in coco["categories"]}
    make_of = {c["name"]: c["make"] for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    gt = {a["image_id"]: a["category_id"] for a in coco["annotations"]}

    best_box = {}
    for d in json.loads((ROOT / "outputs/eval/stanford_cars_test" / YOLO_RUN / "detections.json").read_text()):
        if d["image_id"] not in best_box or d["score"] > best_box[d["image_id"]]["score"]:
            best_box[d["image_id"]] = d
    yolo = {}
    for img_id, true_cls in gt.items():
        d = best_box.get(img_id)
        yolo[files[img_id]] = {"true": cats[true_cls]["name"],
                               "pred": cats[d["category_id"]]["name"] if d else None,
                               "score": d["score"] if d else 0.0, "bbox": d["bbox"] if d else None}
    with open(ROOT / "outputs/vit" / VIT_RUN / "test_predictions.csv", encoding="utf-8") as f:
        vit = {r["file"]: {"pred": r["pred"], "score": float(r["confidence"])} for r in csv.DictReader(f)}
    return {"yolo": yolo, "vit": vit, "make_of": make_of,
            "comparison": json.loads((ROOT / "results/data/comparison.json").read_text())}


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print("  ", OUT / name)


# ------------------------------------------------------------------------------- figures
def model_comparison(D: dict) -> None:
    rows = D["comparison"]["models"]
    labels = ["YOLO11s (640 px)", "ViT-B/16 (224 px, baseline)", "ViT-B/16 (384 px, improved)"]
    colors = [YOLO_C, BASE_C, VIT_C]
    metrics = [("top1", "Top-1 accuracy"), ("top5", "Top-5 accuracy"), ("brand", "Brand accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        vals = [100 * r[key] for r in rows]
        y = range(len(rows))[::-1]
        ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=2, alpha=0.9)
        for yi, v in zip(y, vals):
            ax.text(v - 0.4, yi, f"{v:.2f} %", va="center", ha="right", color=TEXT, fontweight="bold")
        ax.set_xlim(80, 100)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of 8,000 test images")
    axes[0].set_yticks(range(len(rows))[::-1], labels)
    fig.suptitle("Stanford Cars test set: YOLO11s vs ViT-B/16", x=0.01, ha="left", fontweight="bold", fontsize=14)
    fig.text(0.01, -0.06, "Axes start at 80 % to show the differences. YOLO top-1 = class of its best box; "
             "YOLO top-5 is limited by how many distinct classes it detects.", color=TEXT2, fontsize=9)
    fig.tight_layout()
    save(fig, "model_comparison.png")


def agreement(D: dict) -> None:
    a = D["comparison"]["agreement"]
    parts = [("Both correct", a["both_correct"], "#d9d9d9", TEXT),
             ("Only YOLO correct", a["only_yolo_correct"], YOLO_C, "white"),
             ("Only ViT correct", a["only_vit_correct"], VIT_C, TEXT),
             ("Both wrong", a["both_wrong"], "#4d4d4d", "white")]
    n = a["images"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 3.4), height_ratios=[1, 1.15])
    left = 0
    for label, v, c, tc in parts:
        ax.barh(0, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.7)
        if v / n > 0.02:
            ax.text(left + v / 2, 0, f"{v:,}", ha="center", va="center", color=tc, fontweight="bold")
        left += v
    ax.set_xlim(0, n)
    ax.axis("off")
    ax.set_title("Which model is right? All 8,000 test images", pad=10)

    # zoom on the 940 images where at least one model is wrong
    left = 0
    for label, v, c, tc in parts[1:]:
        ax2.barh(0, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.7)
        ax2.text(left + v / 2, 0, f"{label}\n{v} ({100 * v / n:.1f} %)", ha="center", va="center",
                 color=tc, fontweight="bold", fontsize=9.5)
        left += v
    ax2.set_xlim(0, left)
    ax2.axis("off")
    ax2.set_title(f"Zoom on the {left} images where at least one model is wrong", fontsize=10.5, pad=6)
    fig.text(0.01, -0.04, f"McNemar test (only-YOLO vs only-ViT): χ² = {a['mcnemar_chi2']:.2f}, "
             f"p = {a['mcnemar_p']:.3f}.  Oracle (at least one right): {100 * a['oracle_top1']:.1f} %.",
             color=TEXT2, fontsize=9)
    fig.tight_layout()
    save(fig, "agreement.png")


def training_curves(D: dict) -> None:
    with open(ROOT / "outputs/train" / YOLO_RUN / "results.csv") as f:
        y = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    vit = {}
    for run in (VIT_BASE, VIT_RUN):
        with open(ROOT / "outputs/vit" / run / "history.csv") as f:
            vit[run] = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    ep = [r["epoch"] for r in y]
    ax.plot(ep, [100 * r["metrics/mAP50(B)"] for r in y], color=YOLO_C, lw=2, ls="--", label="box mAP50")
    ax.plot(ep, [100 * r["metrics/mAP50-95(B)"] for r in y], color=YOLO_C, lw=2, label="box mAP50-95")
    ax.set_title("YOLO11s: validation box AP per epoch")
    ax.set_xlabel("epoch")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")

    ax = axes[1]
    for run, c, lab in ((VIT_BASE, BASE_C, "ViT 224 px (baseline)"), (VIT_RUN, VIT_C, "ViT 384 px (improved)")):
        h = vit[run]
        ax.plot([r["epoch"] for r in h], [100 * r["val_top1"] for r in h], color=c, lw=2, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1, label=lab)
    yolo_top1 = 100 * D["comparison"]["models"][0]["top1"]
    ax.axhline(yolo_top1, color=YOLO_C, lw=1.2, ls=":")
    ax.text(30, yolo_top1 + 1.5, f"YOLO11s test top-1 ({yolo_top1:.1f} %)", color=TEXT2, ha="right", fontsize=9)
    ax.set_title("ViT-B/16: validation top-1 per epoch")
    ax.set_xlabel("epoch")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "training_curves.png")


def accuracy_by_brand(D: dict) -> None:
    stats = defaultdict(lambda: [0, 0, 0])   # n, yolo correct, vit correct
    for f, yv in D["yolo"].items():
        s = stats[D["make_of"][yv["true"]]]
        s[0] += 1
        s[1] += yv["pred"] == yv["true"]
        s[2] += D["vit"][f]["pred"] == yv["true"]
    brands = sorted(stats, key=lambda b: (stats[b][1] + stats[b][2]) / stats[b][0])
    fig, ax = plt.subplots(figsize=(8, 12))
    for i, b in enumerate(brands):
        n, yc, vc = stats[b]
        ax.plot([100 * yc / n, 100 * vc / n], [i, i], color="#cccccc", lw=1.5, zorder=1)
        # YOLO = larger blue ring under the ViT dot, so equal values stay visible
        ax.scatter(100 * yc / n, i, facecolor="white", edgecolor=YOLO_C, s=95, zorder=3, linewidth=2.2)
        ax.scatter(100 * vc / n, i, color=VIT_C, s=40, zorder=4, edgecolor="white", linewidth=1.2)
    ax.set_yticks(range(len(brands)), [f"{b}  ({stats[b][0]})" for b in brands], fontsize=8.5)
    ax.set_ylim(-0.8, len(brands) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("top-1 accuracy on this brand's test images (%)")
    ax.scatter([], [], facecolor="white", edgecolor=YOLO_C, s=95, linewidth=2.2, label="YOLO11s")
    ax.scatter([], [], color=VIT_C, s=40, label="ViT-B/16 (384 px)")
    ax.legend(loc="lower right")
    ax.set_title("Top-1 accuracy by brand (number of test images in brackets)")
    fig.tight_layout()
    save(fig, "accuracy_by_brand.png")


def letterbox(img: Image.Image, aspect: float = 4 / 3):
    """Pad to a fixed aspect ratio (white) so every panel has the same size; returns the offset."""
    w, h = img.size
    W, H = (w, round(w / aspect)) if w / h > aspect else (round(h * aspect), h)
    W, H = max(W, w), max(H, h)
    canvas = Image.new("RGB", (W, H), "white")
    off = ((W - w) // 2, (H - h) // 2)
    canvas.paste(img, off)
    return canvas, off


def examples(D: dict) -> None:
    rng = random.Random(SEED)
    groups = {"Both correct": [], "Only YOLO correct": [], "Only ViT correct": [], "Both wrong": []}
    for f, yv in sorted(D["yolo"].items()):
        yo, vo = yv["pred"] == yv["true"], D["vit"][f]["pred"] == yv["true"]
        key = ("Both correct" if vo else "Only YOLO correct") if yo else ("Only ViT correct" if vo else "Both wrong")
        groups[key].append(f)
    k = EXAMPLES_PER_ROW
    fig, axes = plt.subplots(len(groups), k, figsize=(4 * k, 4.1 * len(groups)))
    img_dir = ROOT / "data/stanford_cars/images/test"
    for r, (title, items) in enumerate(groups.items()):
        for c, f in enumerate(rng.sample(items, k)):
            ax = axes[r, c]
            yv, vv = D["yolo"][f], D["vit"][f]
            img, (dx, dy) = letterbox(Image.open(img_dir / f).convert("RGB"))
            ax.imshow(img)
            if yv["bbox"]:
                x, y0, w, h = yv["bbox"]
                x, y0 = x + dx, y0 + dy
                ax.add_patch(Rectangle((x, y0), w, h, fill=False, edgecolor=YOLO_C, linewidth=2.5))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            mark = lambda ok: "✔" if ok else "✘"
            ax.set_title(f"Truth: {yv['true']}", fontsize=8.5, fontweight="bold", loc="left", color=TEXT)
            ax.text(0, -0.04, f"{mark(yv['pred'] == yv['true'])} YOLO: {yv['pred'] or 'no box'} ({yv['score']:.0%})",
                    transform=ax.transAxes, fontsize=8.5, va="top", color=YOLO_C)
            ax.text(0, -0.12, f"{mark(vv['pred'] == yv['true'])} ViT: {vv['pred']} ({vv['score']:.0%})",
                    transform=ax.transAxes, fontsize=8.5, va="top", color="#007a62")
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="right",
                        va="center", fontsize=13, fontweight="bold")
    fig.suptitle("Random test images from each group (blue box = YOLO's best detection)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(h_pad=2.5)
    save(fig, "examples.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D = load()
    model_comparison(D)
    agreement(D)
    training_curves(D)
    accuracy_by_brand(D)
    examples(D)


if __name__ == "__main__":
    main()
