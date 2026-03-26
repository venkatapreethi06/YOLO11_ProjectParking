from ultralytics import YOLO
import torch
from pathlib import Path


def train_baseline_yolo11():
    """
    Train baseline YOLOv11 on PKLot dataset without GAN enhancement
    """
    print("=" * 60)
    print("🚗 Training Baseline YOLOv11 on PKLot Dataset")
    print("=" * 60)

    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Path to data.yaml
    data_yaml = Path("./PKLot_GAN/data.yaml")

    if not data_yaml.exists():
        print(f"❌ data.yaml not found at {data_yaml}")
        print("Please run setup_gan_dataset.py first")
        return

    print(f"✅ Using dataset config: {data_yaml}")

    # Load YOLOv11 model
    print("\n📦 Loading YOLOv11 model...")
    model = YOLO("yolo11n.pt")  # Use yolo11m.pt for better accuracy

    # Train model
    print("\n🏋️ Starting YOLOv11 training...")
    print("   This may take 30-60 minutes depending on your GPU...")

    results = model.train(
        data=str(data_yaml),
        epochs=8,
        imgsz=640,
        batch=16,
        device=device,
        workers=4,
        patience=20,
        save=True,
        save_period=10,
        plots=True,
        project="parking_detection",
        name="baseline_yolo11",
        exist_ok=True,
        verbose=True
    )

    print("\n✅ Baseline YOLOv11 Training Complete!")

    # Save model path
    model_path = "parking_detection/baseline_yolo11/weights/best.pt"
    print(f"\n📁 Model saved to: {model_path}")

    # Validate model
    print("\n📊 Validating model on test set...")
    metrics = model.val()

    print(f"\n=== Validation Results ===")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

    # Save metrics to file
    with open("baseline_metrics.txt", "w") as f:
        f.write(f"Baseline YOLOv11 on PKLot\n")
        f.write(f"========================\n")
        f.write(f"Precision: {metrics.box.mp:.4f}\n")
        f.write(f"Recall: {metrics.box.mr:.4f}\n")
        f.write(f"mAP@0.5: {metrics.box.map50:.4f}\n")
        f.write(f"mAP@0.5:0.95: {metrics.box.map:.4f}\n")

    print(f"\n✅ Metrics saved to: baseline_metrics.txt")

    return model


def train_enhanced_yolo11():
    """
    Train enhanced YOLOv11 with data augmentation for weather robustness
    """
    print("\n" + "=" * 60)
    print("🚗 Training Enhanced YOLOv11 (Weather-Augmented)")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_yaml = Path("./PKLot_GAN/data.yaml")

    model = YOLO("yolo11n.pt")

    # Enhanced training with more augmentation
    results = model.train(
        data=str(data_yaml),
        epochs=8,
        imgsz=640,
        batch=16,
        device=device,
        workers=4,
        patience=20,
        save=True,
        plots=True,
        project="parking_detection",
        name="enhanced_yolo11",
        exist_ok=True,

        # Enhanced augmentation for weather robustness
        hsv_h=0.015,  # Hue augmentation
        hsv_s=0.7,  # Saturation augmentation
        hsv_v=0.4,  # Value augmentation
        degrees=0.0,  # Rotation
        translate=0.1,  # Translation
        scale=0.5,  # Scaling
        shear=0.0,  # Shear
        perspective=0.0,  # Perspective
        flipud=0.0,  # Flip up-down
        fliplr=0.5,  # Flip left-right
        mosaic=1.0,  # Mosaic augmentation
        mixup=0.0,  # Mixup augmentation
    )

    print("\n✅ Enhanced YOLOv11 Training Complete!")
    print(f"📁 Model saved to: parking_detection/enhanced_yolo11/weights/best.pt")

    return model


if __name__ == "__main__":
    print("Select training mode:")
    print("1. Train Baseline YOLOv11 (no augmentation)")
    print("2. Train Enhanced YOLOv11 (with weather augmentation)")
    print("3. Train Both")

    choice = input("\nEnter choice (1/2/3): ")

    if choice == '1':
        train_baseline_yolo11()
    elif choice == '2':
        train_enhanced_yolo11()
    elif choice == '3':
        train_baseline_yolo11()
        train_enhanced_yolo11()
    else:
        print("Invalid choice")