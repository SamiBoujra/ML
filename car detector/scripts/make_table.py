"""Collect outputs/eval/<dataset>/<model>/metrics.json into one comparison table.

    python scripts/make_table.py --dataset coco_val2017
Writes outputs/tables/<dataset>.csv and .md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def row(model: str, m: dict) -> dict:
    o = m["overall"]
    r = {"model": model, "AP": o.get("AP"), "AP50": o.get("AP50"), "AP75": o.get("AP75")}
    for g, v in m.get("groups", {}).items():
        r[f"AP_{g}"] = v["AP"]
    for k in ("APr", "APc", "APf"):
        if k in o:
            r[k] = o[k]
    op = m.get("operating_point", {}).get("best_f1")
    if op:
        r.update({"P@bestF1": op["precision"], "R@bestF1": op["recall"],
                  "FPPI@bestF1": op["false_positives_per_image"], "thr@bestF1": op["threshold"]})
    prov = m["provenance"]
    r["ms_median"] = m["timing_ms"]["median"]
    r["images"] = prov["num_images"]
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    a = p.parse_args()
    base = ROOT / "outputs" / "eval" / a.dataset
    rows = [row(d.name, json.loads((d / "metrics.json").read_text()))
            for d in sorted(base.iterdir()) if (d / "metrics.json").exists()]
    df = pd.DataFrame(rows)
    pct = [c for c in df.columns if c.startswith(("AP", "P@", "R@"))]
    df[pct] = (df[pct] * 100).round(1)
    df = df.round(3)
    out = ROOT / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.dataset}.csv", index=False)
    md = df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False)
    (out / f"{a.dataset}.md").write_text(md, encoding="utf-8")
    print(md)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
