
# Import OpenCV for webcam access and displaying video frames.
import cv2

# Import time to calculate the processing FPS.
import time

# Import YOLO from the Ultralytics library.
from ultralytics import YOLO


# Load the pretrained YOLO26 Nano model.
model = YOLO("yolo26n.pt")


# Open the default laptop webcam.
cap = cv2.VideoCapture(0)

# Set webcam frame width.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)

# Set webcam frame height.
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# Check whether the webcam opened successfully.
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()


# Initialize the previous frame timestamp.
previous_time = 0

# Set the minimum detection confidence.
confidence_threshold = 0.35

# Print instructions for the user.
print("Real-time object tracking started.")
print("Press Q to exit.")


# Continue tracking objects until the user exits.
while True:

    # Capture the next webcam frame.
    success, frame = cap.read()

    # Stop if the frame could not be captured.
    if not success:
        print("Error reading webcam frame.")
        break

    # Run YOLO detection and ByteTrack tracking.
    # persist=True maintains tracker information between frames.
    results = model.track(
        source=frame,
        device=0,
        conf=confidence_threshold,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False
    )

    # Get the detection and tracking result for this frame.
    result = results[0]

    # Draw bounding boxes, class labels and available tracking IDs.
    annotated_frame = result.plot()

    # Check whether any bounding boxes were detected.
    if result.boxes is not None and len(result.boxes) > 0:

        # Check whether tracking IDs are available.
        if result.boxes.id is not None:

            # Convert tracking IDs into a Python list.
            track_ids = result.boxes.id.int().cpu().tolist()

            # Convert class IDs into a Python list.
            class_ids = result.boxes.cls.int().cpu().tolist()

            # Count how many tracked objects are currently visible.
            total_tracked = len(track_ids)

            # Print the tracking information for the current frame.
            for track_id, class_id in zip(track_ids, class_ids):

                # Convert the class ID into its object name.
                object_name = model.names[class_id]

                # Print the object name and its tracking ID.
                print(f"Object: {object_name} | Tracking ID: {track_id}")

        else:

            # Tracking IDs may not be available for every detection.
            total_tracked = 0

    else:

        # Set the visible tracked object count to zero.
        total_tracked = 0

    # Calculate the current time.
    current_time = time.time()

    # Calculate approximate processing FPS.
    fps = (
        1 / (current_time - previous_time)
        if previous_time != 0 else 0
    )

    # Update the previous frame timestamp.
    previous_time = current_time

    # Display FPS on the annotated frame.
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display the number of currently tracked objects.
    cv2.putText(
        annotated_frame,
        f"Tracked Objects: {total_tracked}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Display the webcam frame with tracking annotations.
    cv2.imshow("YOLO Real-Time Object Tracking", annotated_frame)

    # Exit when the user presses Q.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release the webcam.
cap.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

# Print the completion message.
print("Object tracking stopped.")
