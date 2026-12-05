"""Images that share the same photo with another image (found by scripts/audit_dataset.py).

results/audit/near_duplicates.csv lists every pair with a dHash distance <= 4. A pair counts as the
same photo if the files are byte-identical, or if it is one of the near-duplicate pairs confirmed
by looking at both images (CONFIRMED_NEAR). The other dHash matches are different photos with a
similar layout (car centred on a white background).
"""

from __future__ import annotations

import csv
from pathlib import Path

# (split_a, file_a, split_b, file_b) as written in near_duplicates.csv; "val" files live in images/train
CONFIRMED_NEAR = {("train", "01179.jpg", "test", "01821.jpg"), ("train", "01937.jpg", "test", "01286.jpg"),
                  ("train", "02032.jpg", "test", "06963.jpg"), ("train", "03175.jpg", "train", "06072.jpg"),
                  ("train", "04248.jpg", "test", "01024.jpg"), ("train", "04323.jpg", "train", "07354.jpg"),
                  ("val", "01074.jpg", "test", "07627.jpg"), ("val", "06857.jpg", "test", "07826.jpg")}


def same_photo_pairs(near_csv: Path) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """[((split, file), (split, file)), ...] for every confirmed same-photo pair."""
    pairs = []
    for r in csv.DictReader(open(near_csv, encoding="utf-8")):
        key = (r["split_a"], r["file_a"], r["split_b"], r["file_b"])
        if r["identical_bytes"] == "True" or key in CONFIRMED_NEAR:
            pairs.append(((r["split_a"], r["file_a"]), (r["split_b"], r["file_b"])))
    return pairs


def duplicated_test_files(near_csv: Path) -> set[str]:
    """Test files whose photo also appears elsewhere (train, val or another test file).
    Removing them gives the 'clean' test subset: no train/test leakage, no conflicting test labels."""
    return {f for pair in same_photo_pairs(near_csv) for s, f in pair if s == "test"}
