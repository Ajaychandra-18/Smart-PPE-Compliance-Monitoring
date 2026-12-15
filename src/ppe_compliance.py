
from ultralytics import YOLO


# Load trained model
model = YOLO(
    "runs/detect/runs/train/ppe_yolo26n/weights/best.pt"
)

# Run inference
results = model.predict(
    source="test_ppe_2.jpg",
    conf=0.25,
    save=True,
    verbose=False
)

ppe_pairs = {
    "helmet": "no_helmet",
    "goggles": "no_goggle",
    "gloves": "no_gloves",
    "boots": "no_boots",
    "vest": "no_vest"
}


def calculate_overlap(worker_box, ppe_box):
    """
    Calculate:
    1. IoU between worker and PPE boxes.
    2. Fraction of PPE box contained in worker box.
    """

    wx1, wy1, wx2, wy2 = worker_box
    px1, py1, px2, py2 = ppe_box

    ix1 = max(wx1, px1)
    iy1 = max(wy1, py1)
    ix2 = min(wx2, px2)
    iy2 = min(wy2, py2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    worker_area = max(0, wx2 - wx1) * max(0, wy2 - wy1)
    ppe_area = max(0, px2 - px1) * max(0, py2 - py1)

    union = worker_area + ppe_area - intersection

    iou = intersection / union if union > 0 else 0.0

    containment = (
        intersection / ppe_area
        if ppe_area > 0 else 0.0
    )

    return iou, containment


for result in results:

    workers = []
    detections = []

    # Collect workers and PPE detections
    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        detection = {
            "class": class_name,
            "box": box.xyxy[0].tolist(),
            "confidence": float(box.conf[0])
        }

        if class_name == "Person":
            workers.append(detection)

        elif class_name in (
            set(ppe_pairs.keys()) |
            set(ppe_pairs.values())
        ):
            detections.append(detection)

    # Initialize one report per worker
    worker_reports = [
        {
            "detected": set(),
            "violations": set()
        }
        for _ in workers
    ]

    # Associate each PPE detection with its best matching worker
    for detection in detections:

        best_worker = None
        best_score = (-1.0, -1.0)

        for worker_index, worker in enumerate(workers):

            iou, containment = calculate_overlap(
                worker["box"],
                detection["box"]
            )

            # Require at least 50% of PPE box inside worker box
            if containment < 0.50:
                continue

            # Prefer higher containment, then higher IoU
            score = (containment, iou)

            if score > best_score:
                best_score = score
                best_worker = worker_index

        if best_worker is None:
            continue

        class_name = detection["class"]
        report = worker_reports[best_worker]

        for present_class, missing_class in ppe_pairs.items():

            if class_name == present_class:
                report["detected"].add(present_class)

            elif class_name == missing_class:
                report["violations"].add(missing_class)

    # Generate report
    print("\n========== PPE COMPLIANCE REPORT ==========")

    for worker_id, report in enumerate(worker_reports, start=1):

        print(f"\nWorker {worker_id}:")

        for present_class, missing_class in ppe_pairs.items():

            if present_class in report["detected"]:
                status = "DETECTED"

            elif missing_class in report["violations"]:
                status = "POTENTIAL VIOLATION"

            else:
                status = "UNKNOWN"

            print(f"{present_class:10}: {status}")

    if not workers:
        print("No workers detected.")

    print("\n===========================================")
