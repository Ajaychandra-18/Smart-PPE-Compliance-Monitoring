
# Import OpenCV for reading, processing and saving video frames.
import cv2

# Import YOLO from the Ultralytics library.
from ultralytics import YOLO

# Import Path to check whether the input video exists.
from pathlib import Path


# Define the path of the input video in the project root folder.
video_path = Path("input_video.mp4")

# Define the path where the processed video will be saved.
output_path = Path("runs/detect/output_video.mp4")


# Check whether the input video file exists.
if not video_path.exists():

    # Display an error if the video file cannot be found.
    print("Error: input_video.mp4 was not found.")

    # Stop the program.
    exit()


# Load the pretrained YOLO26 Nano model.
model = YOLO("yolo26n.pt")


# Open the input video using OpenCV.
cap = cv2.VideoCapture(str(video_path))


# Check whether the video was opened successfully.
if not cap.isOpened():

    # Display an error if the video cannot be opened.
    print("Error: Could not open the video.")

    # Stop the program.
    exit()


# Read the original video's frames per second (FPS).
fps = cap.get(cv2.CAP_PROP_FPS)

# Read the width of the video frames.
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

# Read the height of the video frames.
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Read the total number of frames in the video.
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


# Create the output folder if it does not already exist.
output_path.parent.mkdir(parents=True, exist_ok=True)


# Define the video codec used to save the output MP4 file.
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Create a video writer to save the processed frames.
out = cv2.VideoWriter(
    str(output_path),  # Output video file path.
    fourcc,            # Video codec.
    fps,               # Output video's frame rate.
    (width, height)    # Output video's frame dimensions.
)


# Initialize a counter to track processed frames.
frame_count = 0


# Print information about the input video.
print("Video processing started.")
print("Total frames:", total_frames)
print("Original FPS:", fps)


# Continue processing until all video frames are read.
while True:

    # Read the next frame from the input video.
    ret, frame = cap.read()

    # Stop if no more frames are available.
    if not ret:
        break

    # Run YOLO object detection on the current frame.
    results = model.predict(
        source=frame,       # Current video frame.
        device=0,           # Use the first NVIDIA GPU.
        conf=0.25,          # Minimum confidence threshold.
        verbose=False       # Disable per-frame console messages.
    )

    # Draw bounding boxes and object labels on the frame.
    annotated_frame = results[0].plot()

    # Write the annotated frame into the output video.
    out.write(annotated_frame)

    # Increase the processed frame counter by one.
    frame_count += 1

    # Print progress every 30 frames.
    if frame_count % 30 == 0:
        print(f"Processed {frame_count}/{total_frames} frames")


# Release the input video resource.
cap.release()

# Release the output video writer.
out.release()

# Close any OpenCV windows.
cv2.destroyAllWindows()


# Print the final processing information.
print("Video detection completed!")
print("Total frames processed:", frame_count)
print("Output saved at:", output_path)
