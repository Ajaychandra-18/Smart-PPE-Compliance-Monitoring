from ultralytics import YOLO

# Load the trained PPE model
model = YOLO(
    "runs/detect/runs/train/ppe_yolo26n/weights/best.pt"
)

# Run prediction on an unseen image
results = model.predict(
    source="test_ppe.jpg",
    conf=0.25,
    iou=0.45,
    imgsz=640,
    save=True,
    show=True
)

# Print detected objects and confidence scores
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"{model.names[class_id]} "
            f"| Confidence: {confidence:.2f}"
        )

print("Prediction completed!")
