from ultralytics import YOLO
import torch

def main():
    # Verify GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))

    # Load pretrained YOLO26 Nano model
    model = YOLO("yolo26n.pt")

    # Train on the custom PPE dataset
    results = model.train(
        data="data/ppe.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        patience=15,
        cache=False,
        project="runs/train",
        name="ppe_yolo26n",
        plots=True,
        save=True,
        seed=42,
        deterministic=True
    )

    print("Training completed!")
    print("Results saved in:", results.save_dir)


if __name__ == "__main__":
    main()
