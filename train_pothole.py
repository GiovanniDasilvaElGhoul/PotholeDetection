from ultralytics import YOLO
import torch

def main():
    # Sanity check
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("-" * 50)

    # Load the pretrained YOLOv11-seg model
    model = YOLO("yolo11n-seg.pt")

    # Train on your pothole dataset
    results = model.train(
        data="Potholes-and-Roads-Instance-Segmentation-5/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        patience=15,
        device=0,
        workers=4,
        project="runs/segment",
        name="pothole_run1",
        save=True,
        plots=True,
    )

    print("\n" + "=" * 50)
    print("✅ TRAINING COMPLETE!")
    print("Best model saved at: runs/segment/pothole_run1/weights/best.pt")
    print("=" * 50)


# CRITICAL on Windows — guards against multiprocessing re-import issues
if __name__ == "__main__":
    main()