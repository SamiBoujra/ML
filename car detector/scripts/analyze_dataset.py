"""Exploratory analysis of Stanford Cars: brands, models, body types, years, countries,
class balance and box geometry.

    python scripts/analyze_dataset.py
Writes outputs/cars/: classes.csv, images.csv, summary.md and figures (*.png).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "stanford_cars" / "annotations"
OUT = ROOT / "outputs" / "cars"
INK, SOFT, BAR = "#1f2328", "#6b7280", "#2563c9"   # one hue: every chart shows a single series


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (classes: one row per class, images: one row per image with its box)."""
    frames, classes = [], None
    for split in ("train", "test"):
        coco = json.loads((ANN / f"{split}.json").read_text(encoding="utf-8"))
        imgs = pd.DataFrame(coco["images"]).set_index("id")
        anns = pd.DataFrame(coco["annotations"]).set_index("image_id")
        df = imgs.join(anns[["category_id", "bbox"]])
        df["split"] = split
        frames.append(df.reset_index(drop=True))
        classes = pd.DataFrame(coco["categories"]).rename(columns={"id": "category_id"})
    images = pd.concat(frames, ignore_index=True)
    images[["bx", "by", "bw", "bh"]] = pd.DataFrame(images["bbox"].tolist(), index=images.index)
    images = images.drop(columns="bbox")
    images["box_area_frac"] = images.bw * images.bh / (images.width * images.height)
    images["box_aspect"] = images.bw / images.bh
    images = images.merge(classes, on="category_id")

    counts = images.pivot_table(index="category_id", columns="split", values="file_name",
                                aggfunc="count", fill_value=0)
    classes = classes.merge(counts, on="category_id")
    return classes, images


def barh(series: pd.Series, title: str, xlabel: str, path: Path, top: int | None = None) -> None:
    s = series.sort_values(ascending=True)
    if top:
        s = s.iloc[-top:]
    fig, ax = plt.subplots(figsize=(7.5, max(2.2, 0.26 * len(s) + 1)))
    ax.barh(s.index.astype(str), s.values, color=BAR, height=0.7)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=SOFT)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False, colors=INK, labelsize=9)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def hist(values: pd.Series, title: str, xlabel: str, path: Path, bins: int = 40) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(values, bins=bins, color=BAR, edgecolor="white", linewidth=0.6)
    med = values.median()
    ax.axvline(med, color=INK, linewidth=1.2, linestyle="--")
    ax.text(med, ax.get_ylim()[1] * 0.95, f"  median {med:.2f}", color=INK, fontsize=9, va="top")
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=SOFT)
    ax.set_ylabel("images", color=SOFT)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classes, images = load()
    classes.to_csv(OUT / "classes.csv", index=False)
    images.to_csv(OUT / "images.csv", index=False)
    pd.set_option("display.width", 160)
    lines: list[str] = ["# Stanford Cars: dataset analysis\n"]

    def section(title: str, df: pd.DataFrame | pd.Series) -> None:
        text = df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()
        lines.append(f"\n## {title}\n\n{text}\n")
        print(f"\n=== {title}\n{df.to_string()}")

    # --- overall ---------------------------------------------------------------------------
    overview = pd.Series({
        "classes": len(classes), "makes (brands)": classes.make.nunique(),
        "model families": classes[["make", "model_family"]].drop_duplicates().shape[0],
        "countries": classes.country.nunique(),
        "train images": int((images.split == "train").sum()),
        "test images": int((images.split == "test").sum()),
        "years covered": f"{classes.year.min()}-{classes.year.max()}",
        "grayscale images": int((images["mode"] != "RGB").sum()),
    }, name="value")
    section("Overview", overview.to_frame())

    # --- by brand, country, body, year -----------------------------------------------------
    by_make = images.groupby("make").agg(classes=("category_id", "nunique"), images=("file_name", "count"),
                                         country=("country", "first")).sort_values("images", ascending=False)
    section("Brands (makes)", by_make)
    by_country = images.groupby("country").agg(makes=("make", "nunique"), classes=("category_id", "nunique"),
                                               images=("file_name", "count")).sort_values("images", ascending=False)
    by_country["share_of_images_%"] = (100 * by_country.images / by_country.images.sum()).round(1)
    section("Countries (brand origin)", by_country)
    by_body = classes.groupby("body_coarse").agg(classes=("category_id", "count")).sort_values("classes", ascending=False)
    section("Body types (classes)", by_body)
    by_year = classes.groupby("year").size().rename("classes").to_frame()
    section("Model years (classes)", by_year)

    # --- class balance ---------------------------------------------------------------------
    per_class = classes[["train", "test"]].describe().T[["min", "25%", "50%", "75%", "max"]]
    section("Images per class", per_class)
    extremes = pd.concat([classes.nsmallest(5, "train"), classes.nlargest(5, "train")])[["name", "train", "test"]]
    section("Fewest / most training images", extremes.set_index("name"))

    # --- fine-grained difficulty: sibling classes that differ only by year/body/trim -------
    sib = (classes.groupby(["make", "model_family"])
           .agg(n_classes=("category_id", "count"), classes=("name", lambda s: " | ".join(s)))
           .query("n_classes > 1").sort_values("n_classes", ascending=False))
    lines.append(f"\n{len(sib)} model families contain several classes "
                 f"({int(sib.n_classes.sum())} of {len(classes)} classes): these are the hardest to tell apart.\n")
    section("Confusable sibling classes (same make + model family)", sib)

    # --- box geometry (matters for detection) ----------------------------------------------
    geo = images[["width", "height", "box_area_frac", "box_aspect"]].describe(percentiles=[.05, .5, .95]).T
    section("Image size and box geometry", geo.round(3))

    # --- figures ---------------------------------------------------------------------------
    barh(by_make.images, "Images per brand", "images (train + test)", OUT / "images_per_make.png")
    barh(by_country.images, "Images per brand country of origin", "images (train + test)", OUT / "images_per_country.png")
    barh(by_body.classes, "Classes per body type", "classes", OUT / "classes_per_body.png")
    barh(by_year.classes, "Classes per model year", "classes", OUT / "classes_per_year.png")
    hist(images.box_area_frac, "Share of the image covered by the car's box", "box area / image area",
         OUT / "box_area_fraction.png")

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote tables and figures to {OUT}")


if __name__ == "__main__":
    main()
