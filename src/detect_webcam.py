
# Import OpenCV for webcam access and image display.
import cv2

# Import YOLO from the Ultralytics library.
from ultralytics import YOLO


# Load the pretrained YOLO26 Nano model.
model = YOLO("yolo26n.pt")


# Open the default webcam (usually camera index 0).
cap = cv2.VideoCapture(0)


# Check whether the webcam opened successfully.
if not cap.isOpened():

    # Display an error if the webcam is unavailable.
    print("Error: Could not open webcam.")

    # Stop the program.
    exit()


# Display a message explaining how to stop detection.
print("Webcam detection started. Press 'q' to quit.")


# Keep capturing frames continuously while the webcam is running.
while True:

    # Capture one frame from the webcam.
    # ret indicates whether the frame was captured successfully.
    # frame contains the captured image.
    ret, frame = cap.read()

    # Check whether the frame was captured successfully.
    if not ret:

        # Display an error message.
        print("Error: Could not read webcam frame.")

        # Exit the loop if frame capture fails.
        break


    # Run YOLO object detection on the current webcam frame.
    results = model.predict(
        source=frame,       # Current webcam frame.
        device=0,           # Use the first NVIDIA GPU.
        conf=0.25,          # Minimum confidence threshold: 25%.
        verbose=False       # Avoid printing detection details for every frame.
    )


    # Draw bounding boxes and labels on the detected objects.
    annotated_frame = results[0].plot()


    # Display the annotated webcam frame in a window.
    cv2.imshow("YOLO26 Real-Time Object Detection", annotated_frame)


    # Wait 1 millisecond for a keyboard key.
    # If the user presses 'q', stop the webcam detection loop.
    if cv2.waitKey(1) & 0xFF == ord("q"):

        # Exit the loop.
        break


# Release the webcam so other applications can use it.
cap.release()


# Close all OpenCV display windows.
cv2.destroyAllWindows()


# Print a completion message.
print("Webcam detection stopped.")
