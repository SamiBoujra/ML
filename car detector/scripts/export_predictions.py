"""Run every trained model once per split and store its complete outputs (Phase 1).

HOW TO RUN: click "Run Python File" in VS Code. Settings are in the block below.
Takes about 15-20 min for everything on the RTX 5070 laptop (batch 1, so per-image times are kept).
Existing files are never overwritten: delete a file to recompute it.

Output: outputs/predictions/<model>/<split>.npz   (outputs/ is not in git)
  common    files, labels (class index), gt_box (x, y, w, h in pixels), t_load_ms (JPEG read + decode)
  ViT       logits (N, C) float32, features (N, 768) float16 = [CLS] embedding fed to the classifier,
            t_pre_ms (resize + normalise + copy to GPU), t_fwd_ms (forward, bf16, CUDA-synchronised)
  YOLO      scores (N, C) float32 = sigmoid class scores of the top box, read before NMS,
            top_box (x1, y1, x2, y2), NaN if no box; n_boxes / n_boxes_025 = boxes after NMS with
            score >= 0.001 / >= 0.25; t_pre_ms, t_fwd_ms, t_post_ms = Ultralytics' own split of predict();
            agrees = the pre-NMS top anchor gives the same class and score as predict()'s top box

The train split is exported for the ViT only (features for the Phase 4 out-of-distribution scores).
Next step: evaluate_models.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

# Settings
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
OUT = ROOT / "outputs" / "predictions"
VIT_RUNS = ["vit_b16_384_improved", "vit_b16_cars"]   # folders in outputs/vit/
YOLO_RUN = "yolo11s_cars"                              # folder in outputs/train/
SPLITS = ["test", "val", "train"]
VIT_ONLY_SPLITS = {"train"}
LIMIT = None           # e.g. 50 for a quick check (writes to outputs/predictions_check/ instead)


def split_items(split: str, names: list[str]) -> list[tuple[Path, int, list[float]]]:
    """(image path, class index, gt box xywh) in a fixed order (sorted file names)."""
    coco = json.loads((DATA / "annotations" / ("test.json" if split == "test" else "train.json")).read_text(encoding="utf-8"))
    idx = {c["id"]: names.index(c["name"]) for c in coco["categories"]}
    ann = {a["image_id"]: a for a in coco["annotations"]}
    keep = None if split == "test" else set(json.loads((DATA / "yolo" / "splits.json").read_text())[split])
    folder = DATA / "images" / ("test" if split == "test" else "train")
    items = [(folder / im["file_name"], idx[ann[im["id"]]["category_id"]], ann[im["id"]]["bbox"])
             for im in coco["images"] if keep is None or im["file_name"] in keep]
    items.sort(key=lambda t: t[0].name)
    return items[:LIMIT] if LIMIT else items


def export_vit(run: str, items, names, out: Path) -> None:
    import torch
    from PIL import Image
    from tqdm import tqdm

    from cardetector.models import load_vit

    model, tf, kw, info = load_vit(ROOT / "outputs" / "vit" / run, names)
    feats = []
    hook = model.classifier.register_forward_hook(lambda m, inp, o: feats.append(inp[0][0].float().cpu()))
    n = len(items)
    logits = np.zeros((n, len(names)), np.float32)
    t = np.zeros((n, 3))
    sync = torch.cuda.synchronize
    with torch.no_grad():
        for _ in range(10):   # warm-up
            model(pixel_values=torch.zeros(1, 3, info["img_size"], info["img_size"], device="cuda"), **kw)
        feats.clear()
        for i, (path, _, _) in enumerate(tqdm(items, desc=f"{run} {out.stem}", mininterval=2)):
            t0 = time.perf_counter()
            img = Image.open(path).convert("RGB")
            img.load()
            t1 = time.perf_counter()
            x = tf(img).unsqueeze(0).to("cuda")
            sync()
            t2 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(pixel_values=x, **kw).logits
            sync()
            t3 = time.perf_counter()
            logits[i] = z.float().cpu().numpy()[0]
            t[i] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3]
    hook.remove()
    np.savez_compressed(out, files=np.array([p.name for p, _, _ in items]), labels=np.array([c for _, c, _ in items]),
                        gt_box=np.array([b for _, _, b in items], np.float32), logits=logits,
                        features=torch.stack(feats).numpy().astype(np.float16),
                        t_load_ms=t[:, 0], t_pre_ms=t[:, 1], t_fwd_ms=t[:, 2], settings=json.dumps(info))


def export_yolo(items, names, out: Path) -> None:
    import cv2
    from tqdm import tqdm

    from cardetector.models import YoloScores

    yolo = YoloScores(ROOT / "outputs" / "train" / YOLO_RUN / "weights" / "best.pt", names)
    for _ in range(10):
        yolo(np.zeros((480, 640, 3), np.uint8))
    n = len(items)
    scores = np.zeros((n, len(names)), np.float32)
    top_box = np.full((n, 4), np.nan, np.float32)
    n_boxes, n_boxes_025, agrees = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    t = np.zeros((n, 4))
    for i, (path, _, _) in enumerate(tqdm(items, desc=f"{YOLO_RUN} {out.stem}", mininterval=2)):
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)   # as evaluate_yolo.py
        t1 = time.perf_counter()
        r, vec, ok = yolo(bgr)
        scores[i], agrees[i] = vec, ok
        conf = r.boxes.conf.cpu().numpy()
        n_boxes[i], n_boxes_025[i] = len(conf), int((conf >= 0.25).sum())
        if len(conf):
            top_box[i] = r.boxes.xyxy[int(conf.argmax())].cpu().numpy()
        t[i] = [(t1 - t0) * 1e3, r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]]
    np.savez_compressed(out, files=np.array([p.name for p, _, _ in items]), labels=np.array([c for _, c, _ in items]),
                        gt_box=np.array([b for _, _, b in items], np.float32), scores=scores, top_box=top_box,
                        n_boxes=n_boxes, n_boxes_025=n_boxes_025, agrees=agrees, t_load_ms=t[:, 0],
                        t_pre_ms=t[:, 1], t_fwd_ms=t[:, 2], t_post_ms=t[:, 3], settings=json.dumps(yolo.settings()))
    print(f"  pre-NMS top anchor = predict() top box on {agrees.sum()}/{n} images")


def main() -> None:
    from cardetector.env import environment_info
    from cardetector.models import class_names

    names = class_names(DATA / "annotations" / "test.json")
    root = OUT if LIMIT is None else ROOT / "outputs" / "predictions_check"
    jobs = [(run, s) for run in VIT_RUNS for s in SPLITS] + [(YOLO_RUN, s) for s in SPLITS if s not in VIT_ONLY_SPLITS]
    for run, split in jobs:
        out = root / run / f"{split}.npz"
        if out.exists():
            print(f"exists, skipped: {out.relative_to(ROOT)}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        items = split_items(split, names)
        if run == YOLO_RUN:
            export_yolo(items, names, out)
        else:
            export_vit(run, items, names, out)
        (out.parent / "environment.json").write_text(json.dumps(environment_info(), indent=2))
    print(f"done: {root.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
