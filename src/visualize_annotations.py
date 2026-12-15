
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Dataset paths
DATASET_DIR = Path("data/raw/construction-ppe")
IMAGE_DIR = DATASET_DIR / "images" / "train"
LABEL_DIR = DATASET_DIR / "labels" / "train"

# Class names using the exact IDs from data.yaml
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

# Find images that have matching annotation files
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    image for image in IMAGE_DIR.iterdir()
    if image.suffix.lower() in image_extensions
    and (LABEL_DIR / f"{image.stem}.txt").exists()
]

if not images:
    raise FileNotFoundError("No matching image and label files found.")

# Select one image for inspection
image_path = images[0]
label_path = LABEL_DIR / f"{image_path.stem}.txt"

# Read image using OpenCV
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError(f"Could not read image: {image_path}")

# Convert BGR to RGB for Matplotlib
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get image dimensions
image_height, image_width = image.shape[:2]

# Load YOLO annotations
annotations = label_path.read_text(encoding="utf-8").splitlines()

# Draw every bounding box
for line in annotations:

    values = line.split()

    if len(values) != 5:
        continue

    class_id = int(values[0])
    x_center, y_center, width, height = map(float, values[1:])

    # Convert normalized coordinates to pixel coordinates
    x_center *= image_width
    y_center *= image_height
    width *= image_width
    height *= image_height

    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)

    # Draw bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Get class name
    class_name = CLASS_NAMES.get(class_id, "Unknown")

    # Draw class label
    cv2.putText(
        image,
        class_name,
        (x1, max(y1 - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2
    )

# Display annotated image
plt.figure(figsize=(12, 8))
plt.imshow(image)
plt.title(f"Ground Truth Annotations: {image_path.name}")
plt.axis("off")
plt.tight_layout()
plt.show()
