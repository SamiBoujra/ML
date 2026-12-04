"""Download and lay out the evaluation data.

    python scripts/download_data.py coco          # val2017 images + annotations (~1 GB)
    python scripts/download_data.py lvis          # LVIS v1 val annotations (~64 MB zipped)
    python scripts/download_data.py lvis-images   # LVIS val images that are not in val2017

Layout:
    data/coco/val2017/*.jpg
    data/coco/train2017/*.jpg          (only the images LVIS val needs)
    data/coco/annotations/instances_val2017.json
    data/lvis/lvis_v1_val.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DL = DATA / "downloads"

URLS = {
    "coco_ann": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "coco_val": "http://images.cocodataset.org/zips/val2017.zip",
    "lvis_val": "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip",
}


def fetch(url: str) -> Path:
    DL.mkdir(parents=True, exist_ok=True)
    dst = DL / url.split("/")[-1]
    if dst.exists():
        print(f"exists: {dst.name}")
        return dst
    print(f"downloading {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)
    return dst


def extract(zip_path: Path, dest: Path, members_prefix: str | None = None) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if members_prefix is None or n.startswith(members_prefix)]
        for n in names:  # guard against path traversal in archives
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise ValueError(f"Unsafe path in archive: {n}")
        z.extractall(dest, members=names)


def coco() -> None:
    extract(fetch(URLS["coco_ann"]), DATA / "coco", members_prefix="annotations/instances_val2017")
    if not (DATA / "coco" / "val2017").exists():
        extract(fetch(URLS["coco_val"]), DATA / "coco")
    print("COCO val2017:", len(list((DATA / "coco" / "val2017").glob("*.jpg"))), "images")


def lvis() -> None:
    extract(fetch(URLS["lvis_val"]), DATA / "lvis")
    print("LVIS val annotations ready")


def lvis_images(workers: int = 16) -> None:
    ann = json.loads((DATA / "lvis" / "lvis_v1_val.json").read_text())
    val_dir, train_dir = DATA / "coco" / "val2017", DATA / "coco" / "train2017"
    train_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for img in ann["images"]:
        split, name = img["coco_url"].split("/")[-2:]
        if not (val_dir / name).exists() and not (train_dir / name).exists():
            todo.append((img["coco_url"], train_dir / name))
    print(f"{len(ann['images'])} LVIS val images, {len(todo)} to download")

    def get(item):
        url, dst = item
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dst)

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(get, todo), total=len(todo)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["coco", "lvis", "lvis-images"])
    a = p.parse_args()
    {"coco": coco, "lvis": lvis, "lvis-images": lvis_images}[a.what]()
    sys.exit(0)
