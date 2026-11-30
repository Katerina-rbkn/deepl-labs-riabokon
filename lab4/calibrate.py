import csv
from collections import Counter
from pathlib import Path

import numpy as np


def select_calibration_rows(split_path):
    with open(split_path, encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["part"] == "train"]

    rows.sort(key=lambda row: row["file"])

    if len(rows) != 1200:
        raise ValueError(f"Очікували 1200 навчальних рядків, отримали {len(rows)}")

    rng = np.random.default_rng(0)
    indices = rng.permutation(len(rows))[:200]

    return [rows[i] for i in indices]


if __name__ == "__main__":
    rows = select_calibration_rows("../lab3/split.csv")
    classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

    name_sum = sum(int(Path(row["file"]).stem) for row in rows)
    counts = Counter()

    for row in rows:
        label = row["label"]
        class_name = classes[int(label)] if label.isdigit() else label
        counts[class_name] += 1

    print("Кількість зображень:", len(rows))
    print("Сума числових імен:", name_sum)

    for class_name in classes:
        print(f"{class_name}: {counts[class_name]}")