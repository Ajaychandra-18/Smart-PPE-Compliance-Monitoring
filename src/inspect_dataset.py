
from pathlib import Path

# Dataset location
DATASET_DIR = Path("data/raw/construction-ppe")

# Valid image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Dataset contains 12 classes (IDs 0 to 11)
NUM_CLASSES = 12


def validate_split(split):
    """Validate images and YOLO annotation files for one split."""

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = [
        file for file in image_dir.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {image.stem for image in images}
    label_stems = {label.stem for label in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    invalid_rows = []
    invalid_class_ids = []
    invalid_boxes = []
    empty_labels = 0
    total_objects = 0

    # Check every annotation file
    for label_file in labels:

        # Ignore labels without a corresponding image
        if label_file.stem not in image_stems:
            continue

        content = label_file.read_text(encoding="utf-8").strip()

        # Empty annotation files are allowed, but reported
        if not content:
            empty_labels += 1
            continue

        # Validate each bounding-box annotation
        for line_number, line in enumerate(content.splitlines(), start=1):

            values = line.split()

            # YOLO detection format requires 5 values
            if len(values) != 5:
                invalid_rows.append(
                    f"{label_file.name}, line {line_number}: expected 5 values"
                )
                continue

            try:
                class_id = int(values[0])
                x_center, y_center, width, height = map(float, values[1:])
            except ValueError:
                invalid_rows.append(
                    f"{label_file.name}, line {line_number}: non-numeric values"
                )
                continue

            total_objects += 1

            # Check class ID
            if not 0 <= class_id < NUM_CLASSES:
                invalid_class_ids.append(
                    f"{label_file.name}, line {line_number}: class {class_id}"
                )

            # Check normalized bounding-box coordinates
            coordinates = [x_center, y_center, width, height]

            if (
                not all(0 <= value <= 1 for value in coordinates)
                or width <= 0
                or height <= 0
            ):
                invalid_boxes.append(
                    f"{label_file.name}, line {line_number}: {coordinates}"
                )

    # Display results
    print(f"\n{'=' * 45}")
    print(f"{split.upper()} DATASET VALIDATION")
    print(f"{'=' * 45}")

    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))
    print("Empty label files:", empty_labels)
    print("Total annotated objects:", total_objects)
    print("Invalid annotation rows:", len(invalid_rows))
    print("Invalid class IDs:", len(invalid_class_ids))
    print("Invalid bounding boxes:", len(invalid_boxes))

    # Show examples of errors, if any
    for errors in [invalid_rows, invalid_class_ids, invalid_boxes]:
        for error in errors[:5]:
            print("ERROR:", error)

    if missing_labels:
        print("Images without labels:", list(missing_labels)[:5])

    if missing_images:
        print("Labels without images:", list(missing_images)[:5])


if __name__ == "__main__":

    # Validate training and validation datasets
    validate_split("train")
    validate_split("val")
