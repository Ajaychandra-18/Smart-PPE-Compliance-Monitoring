from ultralytics import YOLO


def main():

    # Load the trained PPE model
    model = YOLO(
        "runs/detect/runs/train/ppe_yolo26n/weights/best.pt"
    )

    # Evaluate on the validation dataset
    metrics = model.val(
        data="data/ppe.yaml",
        split="val",
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        plots=True,
        project="runs/evaluation",
        name="ppe_validation"
    )

    # Print overall evaluation metrics
    print("\n========== PPE MODEL EVALUATION ==========")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")

    # Print per-class metrics
    print("\n========== PER-CLASS PERFORMANCE ==========")

    for class_id, class_name in model.names.items():
        print(
            f"{class_name:12} | "
            f"Precision: {metrics.box.p[class_id]:.3f} | "
            f"Recall: {metrics.box.r[class_id]:.3f} | "
            f"mAP50: {metrics.box.ap50[class_id]:.3f}"
        )


if __name__ == "__main__":
    main()
