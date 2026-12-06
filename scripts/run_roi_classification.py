"""Phase 2, architecture C: run the existing ViT on regions of interest (val + test).

HOW TO RUN: click "Run Python File" in VS Code, after export_predictions.py. ~15 min on the RTX 5070 laptop.
Existing outputs are skipped (delete a folder to recompute it).

Boxes: YOLO's top box (stored by export_predictions.py, before NMS = after NMS for the top box) or the
ground-truth box (oracle). Modes and margins: see docs/phase2_hybrid.md and src/cardetector/roi.py.
The variant "none_full" runs the unchanged full image through the same batched code: its predictions
must match Phase 1 (checks that this pipeline is equivalent to the export).

Output: outputs/phase2/roi/<box>_<variant>/<split>.npz  (logits, files, labels)
        outputs/phase2/roi/crop_time.json                (median ROI extraction time, ms)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

# Settings
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stanford_cars"
PRED = ROOT / "outputs" / "predictions"
VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
OUT = ROOT / "outputs" / "phase2" / "roi"
VARIANTS = {            # name -> (mode, margin)
    "tight": ("crop", 0.0),
    "m10": ("crop", 0.10),
    "m20": ("crop", 0.20),
    "letterbox_m10": ("letterbox", 0.10),
    "mask_m10": ("mask", 0.10),
}
BOXES = ["yolo", "gt"]
SPLITS = ["val", "test"]
BATCH = 32
WORKERS = 4            # set 0 if Windows data-loader errors
LIMIT = None           # e.g. 64 for a quick check (writes to outputs/phase2/roi_check/)


class RoiDataset:      # top-level class: required for Windows multi-process loading
    def __init__(self, paths, boxes, mode, margin, size, transform):
        self.paths, self.boxes, self.mode, self.margin, self.size, self.tf = paths, boxes, mode, margin, size, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        from cardetector.roi import make_roi
        img = Image.open(self.paths[i]).convert("RGB")
        box = None if self.boxes is None else self.boxes[i]
        if self.mode != "full":
            img = make_roi(img, box, self.mode, self.margin, self.size)
        return self.tf(img)


def boxes_for(split: str, source: str):
    d = np.load(PRED / "yolo11s_cars" / f"{split}.npz")
    folder = DATA / "images" / ("test" if split == "test" else "train")
    paths = [str(folder / f) for f in d["files"]]
    if source == "yolo":
        boxes = d["top_box"]                                    # xyxy, NaN if no box
    else:
        x, y, w, h = d["gt_box"].T
        boxes = np.stack([x, y, x + w, y + h], 1)
    n = LIMIT or len(paths)
    return paths[:n], boxes[:n], d["files"][:n], d["labels"][:n]


def main() -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from cardetector.models import class_names, load_vit
    from cardetector.roi import make_roi

    names = class_names(DATA / "annotations" / "test.json")
    model, tf, kw, info = load_vit(VIT_RUN, names)
    size = info["img_size"]
    root = OUT if LIMIT is None else OUT.parent / "roi_check"
    jobs = [("none", "full", "full", 0.0, "test")]
    jobs += [(b, v, m, mg, s) for b in BOXES for v, (m, mg) in VARIANTS.items() for s in SPLITS]
    for box_src, var, mode, margin, split in jobs:
        out = root / f"{box_src}_{var}" / f"{split}.npz"
        if out.exists():
            print(f"exists, skipped: {out.relative_to(ROOT)}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        paths, boxes, files, labels = boxes_for(split, "yolo" if box_src == "none" else box_src)
        ds = RoiDataset(paths, None if box_src == "none" else boxes, mode, margin, size, tf)
        dl = DataLoader(ds, batch_size=BATCH, num_workers=WORKERS, pin_memory=True)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x in tqdm(dl, desc=f"{box_src}_{var} {split}", mininterval=2):
                logits.append(model(pixel_values=x.to("cuda", non_blocking=True), **kw).logits.float().cpu())
        np.savez_compressed(out, logits=torch.cat(logits).numpy(), files=files, labels=labels,
                            settings=json.dumps({"box": box_src, "mode": mode, "margin": margin, **info}))

    # ROI extraction time (CPU, PIL), on decoded test images, for the latency estimate of architecture C
    t_file = root / "crop_time.json"
    if not t_file.exists():
        paths, boxes, _, _ = boxes_for("test", "yolo")
        imgs = [Image.open(p).convert("RGB") for p in paths[:300]]
        res = {}
        for var, (mode, margin) in VARIANTS.items():
            t = []
            for img, b in zip(imgs, boxes[:300]):
                t0 = time.perf_counter()
                make_roi(img, b, mode, margin, size)
                t.append((time.perf_counter() - t0) * 1e3)
            res[var] = float(np.median(t))
        t_file.write_text(json.dumps(res, indent=2))
    print(f"done: {root.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
