
import torch
from ultralytics import YOLO

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# Load pretrained YOLO26 nano
model = YOLO("yolo26n.pt")

# Detect objects using GPU
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    conf=0.25,
    save=True
)

# Display detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"Object: {model.names[class_id]} | "
            f"Confidence: {confidence:.2f}"
        )

print("Detection completed!")
