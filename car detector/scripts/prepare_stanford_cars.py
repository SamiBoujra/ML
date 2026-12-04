"""Convert the Stanford Cars parquet mirror into our standard COCO layout.

Source: huggingface.co/datasets/naufalso/stanford_cars (the official Stanford URLs
are offline since ~2023). This mirror has boxes and class names but lacks ~41 images
per split vs. the official 8,144/8,041 split; we record which ones.

Output:
    data/stanford_cars/images/{train,test}/<original file name>.jpg
    data/stanford_cars/annotations/{train,test}.json   (COCO format, 1 box per image)
Each category also carries parsed metadata: make, model, body, year, country...
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

from ovdbench.data.cars_meta import parse_car_name

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "stanford_cars" / "parquet"
DST = ROOT / "data" / "stanford_cars"
OFFICIAL_SIZES = {"train": 8144, "test": 8041}


def convert(split: str) -> dict:
    img_dir = DST / "images" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    images, annotations, names = [], [], {}
    files = sorted(SRC.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files for {split} in {SRC}")
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in tqdm(pf.iter_batches(batch_size=256), desc=path.name, total=pf.num_row_groups):
            for row in batch.to_pylist():
                img = row["image_path"]
                file_name = Path(img["path"]).name
                if Path(file_name).suffix.lower() != ".jpg" or "/" in file_name or "\\" in file_name:
                    raise ValueError(f"Unexpected file name {img['path']!r}")
                out = img_dir / file_name
                if not out.exists():
                    out.write_bytes(img["bytes"])
                with Image.open(io.BytesIO(img["bytes"])) as im:
                    w, h, mode = im.width, im.height, im.mode
                image_id = len(images) + 1
                images.append({"id": image_id, "file_name": file_name, "width": w, "height": h, "mode": mode})
                x0, y0, x1, y1 = row["x_min"], row["y_min"], row["x_max"], row["y_max"]
                annotations.append({
                    "id": image_id, "image_id": image_id, "category_id": row["label"],  # mirror labels are 1-based, = official ids
                    "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
                })
                prev = names.setdefault(row["label"], row["car_name"])
                if prev != row["car_name"]:
                    raise ValueError(f"Label {row['label']} has two names: {prev!r} / {row['car_name']!r}")

    categories = [{"id": cid, "name": name, **parse_car_name(name)} for cid, name in sorted(names.items())]
    coco = {"info": {"source": "naufalso/stanford_cars (HF mirror of Krause et al. 2013)",
                     "official_num_images": OFFICIAL_SIZES[split], "num_images": len(images)},
            "images": images, "annotations": annotations, "categories": categories}
    (DST / "annotations").mkdir(parents=True, exist_ok=True)
    (DST / "annotations" / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")
    print(f"{split}: {len(images)} images (official {OFFICIAL_SIZES[split]}), {len(categories)} classes")
    return coco


if __name__ == "__main__":
    for s in ("train", "test"):
        convert(s)
