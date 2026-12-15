
# Import OpenCV for webcam access and image processing.
import cv2

# Import time to calculate real-time FPS.
import time

# Import Counter to count detected objects by class.
from collections import Counter

# Import YOLO from Ultralytics.
from ultralytics import YOLO


# Load the pretrained YOLO26 Nano model.
model = YOLO("yolo26n.pt")


# Open the default laptop webcam.
cap = cv2.VideoCapture(0)

# Set webcam frame width to 640 pixels.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)

# Set webcam frame height to 480 pixels.
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# Check whether the webcam opened successfully.
if not cap.isOpened():
    print("Error: Webcam could not be opened.")
    exit()


# Initialize the previous frame time.
previous_time = 0

# Set the confidence threshold for detections.
confidence_threshold = 0.35


# Display startup information.
print("Real-time YOLO detection started.")
print("Press Q to exit.")


# Run detection continuously until the user exits.
while True:

    # Capture a frame from the webcam.
    success, frame = cap.read()

    # Stop if the webcam frame cannot be read.
    if not success:
        print("Error reading webcam frame.")
        break

    # Run YOLO detection on the current frame using GPU 0.
    results = model.predict(
        source=frame,
        device=0,
        conf=confidence_threshold,
        verbose=False
    )

    # Draw bounding boxes and labels on the frame.
    annotated_frame = results[0].plot()

    # Get the class IDs of all detected objects.
    class_ids = results[0].boxes.cls.tolist()

    # Convert class IDs into readable object names.
    object_names = [model.names[int(class_id)] for class_id in class_ids]

    # Count how many times each object class was detected.
    object_counts = Counter(object_names)

    # Calculate the current time.
    current_time = time.time()

    # Calculate FPS using the time difference between frames.
    fps = 1 / (current_time - previous_time) if previous_time != 0 else 0

    # Store the current time for the next frame.
    previous_time = current_time

    # Display FPS on the video frame.
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display the total number of detected objects.
    cv2.putText(
        annotated_frame,
        f"Objects: {len(object_names)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Set the starting vertical position for object counts.
    y_position = 105

    # Display the count for each detected object class.
    for object_name, count in object_counts.items():

        # Prepare the object count text.
        text = f"{object_name}: {count}"

        # Draw the object count on the video frame.
        cv2.putText(
            annotated_frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

        # Move down for the next object count.
        y_position += 30

    # Display the final annotated webcam frame.
    cv2.imshow("Real-Time YOLO Object Detection", annotated_frame)

    # Check whether the user pressed Q to exit.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release the webcam resource.
cap.release()

# Close all OpenCV windows.
cv2.destroyAllWindows()

# Display the completion message.
print("Real-time detection stopped.")
