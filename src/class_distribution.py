
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("data/raw/construction-ppe")

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest"
}


def count_classes(split):
    label_dir = DATASET_DIR / "labels" / split
    counts = Counter()

    for label_file in label_dir.glob("*.txt"):
        lines = label_file.read_text(encoding="utf-8").splitlines()

        for line in lines:
            values = line.split()

            if len(values) == 5:
                class_id = int(values[0])
                counts[class_id] += 1

    return counts


for split in ["train", "val"]:

    counts = count_classes(split)

    print(f"\n{'=' * 40}")
    print(f"{split.upper()} CLASS DISTRIBUTION")
    print(f"{'=' * 40}")

    for class_id, class_name in CLASS_NAMES.items():
        print(f"{class_name:12} : {counts[class_id]}")

    print("Total objects:", sum(counts.values()))
