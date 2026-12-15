
# Import OpenCV for webcam access and drawing.
import cv2

# Import time to calculate FPS.
import time

# Import YOLO from Ultralytics.
from ultralytics import YOLO


# Load the pretrained YOLO26 Nano model.
model = YOLO("yolo26n.pt")

# Open the default webcam.
cap = cv2.VideoCapture(0)

# Set the webcam frame width.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)

# Set the webcam frame height.
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Check whether the webcam opened successfully.
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()


# Store the previous vertical center position of each tracked person.
previous_positions = {}

# Store IDs of people who have already crossed in the entry direction.
counted_entries = set()

# Store IDs of people who have already crossed in the exit direction.
counted_exits = set()

# Initialize the total entry count.
entry_count = 0

# Initialize the total exit count.
exit_count = 0

# Set the horizontal position of the virtual counting line.
line_y = 240

# Initialize the previous frame time for FPS calculation.
previous_time = time.time()

# Display startup instructions.
print("People counting started. Press Q to exit.")


# Continuously process webcam frames.
while True:

    # Capture a frame from the webcam.
    success, frame = cap.read()

    # Stop if the frame cannot be captured.
    if not success:
        print("Error reading webcam frame.")
        break

    # Run object detection and ByteTrack tracking.
    results = model.track(
        source=frame,
        device=0,
        classes=[0],             # COCO class 0 represents a person.
        conf=0.35,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False
    )

    # Get the detection result for the current frame.
    result = results[0]

    # Get the frame height and width.
    height, width = frame.shape[:2]

    # Draw the horizontal virtual counting line.
    cv2.line(
        frame,
        (0, line_y),
        (width, line_y),
        (0, 255, 255),
        2
    )

    # Check whether detections and tracking IDs are available.
    if result.boxes is not None and result.boxes.id is not None:

        # Get the bounding box coordinates.
        boxes = result.boxes.xyxy.cpu().tolist()

        # Get the tracking IDs.
        track_ids = result.boxes.id.int().cpu().tolist()

        # Process every tracked person.
        for box, track_id in zip(boxes, track_ids):

            # Extract the bounding box coordinates.
            x1, y1, x2, y2 = map(int, box)

            # Calculate the horizontal center of the bounding box.
            center_x = (x1 + x2) // 2

            # Calculate the vertical center of the bounding box.
            center_y = (y1 + y2) // 2

            # Draw the person's bounding box.
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw a circle at the center of the person.
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            # Display the person's tracking ID.
            cv2.putText(
                frame,
                f"Person ID: {track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Check whether this person was seen in an earlier frame.
            if track_id in previous_positions:

                # Retrieve the person's previous vertical position.
                previous_y = previous_positions[track_id]

                # Detect movement from above the line to below it.
                if previous_y < line_y <= center_y:

                    # Count this entry only once for this tracking ID.
                    if track_id not in counted_entries:

                        # Increase the entry count.
                        entry_count += 1

                        # Remember that this ID has entered.
                        counted_entries.add(track_id)

                        # Print the entry event.
                        print(f"Person {track_id} entered.")

                # Detect movement from below the line to above it.
                elif previous_y > line_y >= center_y:

                    # Count this exit only once for this tracking ID.
                    if track_id not in counted_exits:

                        # Increase the exit count.
                        exit_count += 1

                        # Remember that this ID has exited.
                        counted_exits.add(track_id)

                        # Print the exit event.
                        print(f"Person {track_id} exited.")

            # Update the person's latest vertical position.
            previous_positions[track_id] = center_y

    # Calculate the current time.
    current_time = time.time()

    # Calculate approximate FPS.
    fps = 1 / max(current_time - previous_time, 1e-6)

    # Update the previous frame time.
    previous_time = current_time

    # Display the entry count.
    cv2.putText(
        frame,
        f"Entries: {entry_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display the exit count.
    cv2.putText(
        frame,
        f"Exits: {exit_count}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # Display the current occupancy estimate.
    cv2.putText(
        frame,
        f"Net Count: {entry_count - exit_count}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # Display the approximate processing FPS.
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Display the webcam output.
    cv2.imshow("YOLO People Counting System", frame)

    # Stop when the user presses Q.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release the webcam.
cap.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

# Print the final counting results.
print("Final entry count:", entry_count)
print("Final exit count:", exit_count)
print("Final net count:", entry_count - exit_count)
