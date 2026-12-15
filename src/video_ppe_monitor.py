
import os
import cv2
from ultralytics import YOLO


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

MODEL_PATH = "runs/detect/runs/train/ppe_yolo26n/weights/best.pt"
VIDEO_PATH = "input_video.mp4"
OUTPUT_DIR = "runs/ppe_monitor"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "ppe_monitor_output.mp4")

CONFIDENCE = 0.25
CONTAINMENT_THRESHOLD = 0.50

PPE_PAIRS = {
    "helmet": "no_helmet",
    "goggles": "no_goggle",
    "gloves": "no_gloves",
    "boots": "no_boots",
    "vest": "no_vest"
}


# -----------------------------------------
# PPE ASSOCIATION
# -----------------------------------------

def calculate_containment(worker_box, ppe_box):
    """
    Calculate the fraction of a PPE box
    contained inside a worker bounding box.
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

    ppe_area = (
        max(0, px2 - px1) *
        max(0, py2 - py1)
    )

    if ppe_area == 0:
        return 0.0

    return intersection / ppe_area


def get_worker_status(worker, detections):
    """
    Associate PPE detections with one worker.
    Return DETECTED, POTENTIAL VIOLATION or UNKNOWN.
    """

    detected_ppe = set()
    violations = set()

    for detection in detections:

        containment = calculate_containment(
            worker["box"],
            detection["box"]
        )

        if containment < CONTAINMENT_THRESHOLD:
            continue

        class_name = detection["class"]

        for present_class, missing_class in PPE_PAIRS.items():

            if class_name == present_class:
                detected_ppe.add(present_class)

            elif class_name == missing_class:
                violations.add(missing_class)

    status = {}

    for present_class, missing_class in PPE_PAIRS.items():

        if present_class in detected_ppe:
            status[present_class] = "DETECTED"

        elif missing_class in violations:
            status[present_class] = "POTENTIAL VIOLATION"

        else:
            status[present_class] = "UNKNOWN"

    return status


# -----------------------------------------
# MAIN VIDEO MONITORING
# -----------------------------------------

def main():

    # Check input video
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load trained model
    model = YOLO(MODEL_PATH)

    print("Loaded PPE detection model.")
    print("Starting video monitoring...")

    # Read source video FPS
    cap = cv2.VideoCapture(VIDEO_PATH)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if fps <= 0:
        fps = 25.0

    writer = None
    frame_count = 0

    # Track workers using ByteTrack
    results = model.track(
        source=VIDEO_PATH,
        tracker="bytetrack.yaml",
        persist=True,
        conf=CONFIDENCE,
        stream=True,
        verbose=False
    )

    for result in results:

        frame_count += 1

        # Get annotated frame
        frame = result.plot()

        workers = []
        detections = []

        boxes = result.boxes

        if boxes is not None:

            for box in boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id]

                coordinates = box.xyxy[0].tolist()

                # Get tracking ID
                track_id = None

                if box.id is not None:
                    track_id = int(box.id[0])

                # Collect tracked workers
                if class_name == "Person":

                    if track_id is None:
                        continue

                    workers.append({
                        "id": track_id,
                        "box": coordinates
                    })

                # Collect PPE detections
                elif (
                    class_name in PPE_PAIRS or
                    class_name in PPE_PAIRS.values()
                ):

                    detections.append({
                        "class": class_name,
                        "box": coordinates
                    })

        # Generate worker-wise compliance status
        for worker in workers:

            status = get_worker_status(
                worker,
                detections
            )

            x1, y1, x2, y2 = map(
                int,
                worker["box"]
            )

            worker_id = worker["id"]

            # Draw worker identification
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 200, 0),
                2
            )

            # Compact status text
            status_text = (
                f"ID {worker_id} | "
                f"H:{status['helmet'][:1]} "
                f"G:{status['goggles'][:1]} "
                f"Gl:{status['gloves'][:1]} "
                f"B:{status['boots'][:1]} "
                f"V:{status['vest'][:1]}"
            )

            cv2.putText(
                frame,
                status_text,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                2
            )

        # Initialize video writer
        if writer is None:

            height, width = frame.shape[:2]

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            writer = cv2.VideoWriter(
                OUTPUT_PATH,
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "Could not create output video."
                )

        writer.write(frame)

        if frame_count % 100 == 0:
            print(
                f"Processed {frame_count} frames"
            )

    if writer is not None:
        writer.release()

    print("\n========== MONITORING COMPLETE ==========")
    print("Total frames processed:", frame_count)
    print("Output video:", OUTPUT_PATH)
    print("==========================================")


if __name__ == "__main__":
    main()
