
import os
import csv
import cv2
from datetime import datetime
from ultralytics import YOLO


# =========================================
# CONFIGURATION
# =========================================

MODEL_PATH = "runs/detect/runs/train/ppe_yolo26n/weights/best.pt"
VIDEO_PATH = "input_video.mp4"

OUTPUT_DIR = "runs/ppe_monitor"
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "ppe_violation_monitor.mp4"
)
OUTPUT_CSV = os.path.join(
    OUTPUT_DIR, "violations.csv"
)

CONFIDENCE = 0.25
CONTAINMENT_THRESHOLD = 0.50

VIOLATION_DURATION = 2.0  # seconds
TRACK_GAP_TOLERANCE = 0.5  # seconds

PPE_PAIRS = {
    "helmet": "no_helmet",
    "goggles": "no_goggle",
    "gloves": "no_gloves",
    "boots": "no_boots",
    "vest": "no_vest"
}


# =========================================
# PPE ASSOCIATION
# =========================================

def calculate_containment(worker_box, ppe_box):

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

    detected = set()
    violations = set()

    for detection in detections:

        containment = calculate_containment(
            worker["box"],
            detection["box"]
        )

        if containment < CONTAINMENT_THRESHOLD:
            continue

        class_name = detection["class"]

        for present, missing in PPE_PAIRS.items():

            if class_name == present:
                detected.add(present)

            elif class_name == missing:
                violations.add(missing)

    status = {}

    for present, missing in PPE_PAIRS.items():

        if present in detected:
            status[present] = "DETECTED"

        elif missing in violations:
            status[present] = "POTENTIAL VIOLATION"

        else:
            status[present] = "UNKNOWN"

    return status


# =========================================
# CSV LOGGER
# =========================================

def save_violation(writer, worker_id, ppe, start_frame,
                   end_frame, fps):

    duration = (end_frame - start_frame) / fps

    writer.writerow({
        "worker_id": worker_id,
        "ppe_category": ppe,
        "violation_type": PPE_PAIRS[ppe],
        "start_time_seconds": round(start_frame / fps, 2),
        "end_time_seconds": round(end_frame / fps, 2),
        "duration_seconds": round(duration, 2),
        "recorded_at": datetime.now().isoformat(
            timespec="seconds"
        )
    })


# =========================================
# MAIN
# =========================================

def main():

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = YOLO(MODEL_PATH)

    # Read video metadata
    cap = cv2.VideoCapture(VIDEO_PATH)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if fps <= 0:
        fps = 25.0

    print("Video FPS:", fps)
    print("Violation threshold:", VIOLATION_DURATION, "seconds")

    # Store ongoing violation states
    active_violations = {}

    # Prevent duplicate CSV records
    logged_violations = set()

    frame_count = 0
    writer = None

    csv_fields = [
        "worker_id",
        "ppe_category",
        "violation_type",
        "start_time_seconds",
        "end_time_seconds",
        "duration_seconds",
        "recorded_at"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_fields
        )

        csv_writer.writeheader()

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
            current_time = frame_count / fps

            frame = result.plot()

            workers = []
            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    coordinates = box.xyxy[0].tolist()

                    if class_name == "Person":

                        if box.id is None:
                            continue

                        workers.append({
                            "id": int(box.id[0]),
                            "box": coordinates
                        })

                    elif (
                        class_name in PPE_PAIRS or
                        class_name in PPE_PAIRS.values()
                    ):

                        detections.append({
                            "class": class_name,
                            "box": coordinates
                        })

            # Remember which worker IDs appeared this frame
            visible_workers = set()

            for worker in workers:

                worker_id = worker["id"]
                visible_workers.add(worker_id)

                status = get_worker_status(
                    worker,
                    detections
                )

                x1, y1, x2, y2 = map(
                    int, worker["box"]
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 200, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Worker ID: {worker_id}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 200, 0),
                    2
                )

                for ppe, state in status.items():

                    key = (worker_id, ppe)

                    if state == "POTENTIAL VIOLATION":

                        if key not in active_violations:

                            active_violations[key] = {
                                "start_frame": frame_count,
                                "last_seen_frame": frame_count
                            }

                        else:

                            active_violations[key][
                                "last_seen_frame"
                            ] = frame_count

                        violation = active_violations[key]

                        duration = (
                            frame_count - violation["start_frame"]
                        ) / fps

                        if duration >= VIOLATION_DURATION:

                            if key not in logged_violations:

                                save_violation(
                                    csv_writer,
                                    worker_id,
                                    ppe,
                                    violation["start_frame"],
                                    frame_count,
                                    fps
                                )

                                csv_file.flush()
                                logged_violations.add(key)

                                print(
                                    f"VIOLATION LOGGED: "
                                    f"Worker {worker_id} - {ppe}"
                                )

                    # Display status
                    if state == "POTENTIAL VIOLATION":
                        color = (0, 0, 255)
                    elif state == "DETECTED":
                        color = (0, 255, 0)
                    else:
                        color = (0, 165, 255)

                    cv2.putText(
                        frame,
                        f"{ppe}: {state}",
                        (x1, min(y2 - 5, y1 + 25 + list(PPE_PAIRS).index(ppe) * 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1
                    )

            # Retain violation state briefly through missed frames.
            # Reset after a longer gap or when the worker is no longer
            # tracked.
            for key in list(active_violations):

                worker_id, ppe = key
                state = active_violations[key]

                if worker_id not in visible_workers:
                    continue

                gap = (
                    frame_count - state["last_seen_frame"]
                ) / fps

                if gap > TRACK_GAP_TOLERANCE:

                    del active_violations[key]
                    logged_violations.discard(key)

            # Initialize output video
            if writer is None:

                height, width = frame.shape[:2]

                writer = cv2.VideoWriter(
                    OUTPUT_VIDEO,
                    cv2.VideoWriter_fourcc(*"mp4v"),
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
    print("Frames processed:", frame_count)
    print("CSV report:", OUTPUT_CSV)
    print("Annotated video:", OUTPUT_VIDEO)
    print("==========================================")


if __name__ == "__main__":
    main()
