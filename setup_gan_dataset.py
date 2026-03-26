import os
import shutil
import yaml
import pandas as pd
from pathlib import Path
import random


def setup_gan_dataset():
    """
    Setup PKLot dataset for GAN + YOLOv11 project
    """
    print("=" * 60)
    print("🎯 Setting up PKLot Dataset for GAN + YOLOv11")
    print("=" * 60)

    # Source folder with labels
    source_folder = Path("./PKLot.v1-raw.yolov8")

    if not source_folder.exists():
        print("❌ Source folder not found: PKLot.v1-raw.yolov8/")
        return

    print(f"✅ Found source dataset at: {source_folder}/")

    # Create target directory
    target_path = Path("./PKLot_GAN")

    # Create folder structure
    for split in ['train', 'valid', 'test']:
        for subfolder in ['images', 'labels', 'weather_annotations']:
            folder_path = target_path / split / subfolder
            folder_path.mkdir(parents=True, exist_ok=True)
            print(f"📁 Created: {folder_path}")

    # Copy images and labels from source
    print("\n📋 Copying images and labels...")

    for split in ['train', 'valid', 'test']:
        source_images = source_folder / split / 'images'
        source_labels = source_folder / split / 'labels'

        target_images = target_path / split / 'images'
        target_labels = target_path / split / 'labels'

        # Copy images
        if source_images.exists():
            img_files = list(source_images.glob("*.*"))
            for img in img_files:
                shutil.copy2(img, target_images / img.name)
            print(f"   ✅ Copied {len(img_files)} images to {split}/images")

        # Copy labels
        if source_labels.exists():
            lbl_files = list(source_labels.glob("*.txt"))
            for lbl in lbl_files:
                shutil.copy2(lbl, target_labels / lbl.name)
            print(f"   ✅ Copied {len(lbl_files)} labels to {split}/labels")

    # Create weather annotations from PKLot filenames
    print("\n🌤️ Creating weather annotations...")

    weather_stats = {'sunny': 0, 'cloudy': 0, 'rainy': 0, 'unknown': 0}

    for split in ['train', 'valid', 'test']:
        images_path = target_path / split / 'images'
        weather_file = target_path / split / 'weather_annotations' / 'weather_labels.csv'

        weather_data = []

        for img in images_path.glob("*.jpg"):
            filename = img.name.lower()

            # PKLot filenames contain date/time, but weather is indicated in the folder structure
            # For now, we'll simulate based on image properties
            # In a full implementation, you'd use actual weather data from PKLot metadata

            # Simple heuristic based on brightness (for demonstration)
            # In reality, you'd want to use the actual weather labels from PKLot

            # For this setup, we'll create balanced weather labels
            # You can manually assign weather based on image characteristics
            import cv2
            img_cv = cv2.imread(str(img))
            if img_cv is not None:
                gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                brightness = gray.mean()

                if brightness > 150:
                    weather = 'sunny'
                elif brightness > 80:
                    weather = 'cloudy'
                else:
                    weather = 'rainy'
            else:
                weather = 'unknown'

            weather_stats[weather] += 1
            weather_data.append(f"{img.name},{weather}\n")

        with open(weather_file, 'w') as f:
            f.write("filename,weather\n")
            f.writelines(weather_data)

        print(f"   ✅ Created weather annotations for {split}: {len(weather_data)} images")

    print(f"\n📊 Weather distribution:")
    for weather, count in weather_stats.items():
        print(f"   {weather}: {count} images ({count / sum(weather_stats.values()) * 100:.1f}%)")

    # Copy and modify data.yaml
    source_yaml = source_folder / 'data.yaml'
    target_yaml = target_path / 'data.yaml'

    if source_yaml.exists():
        with open(source_yaml, 'r') as f:
            config = yaml.safe_load(f)

        # Update paths for our structure
        config['path'] = './PKLot_GAN'
        config['train'] = 'train/images'
        config['val'] = 'valid/images'
        config['test'] = 'test/images'

        # Update class names to simpler format
        config['names'] = ['empty', 'occupied']

        with open(target_yaml, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"\n✅ Created data.yaml at: {target_yaml}")
        print(f"\n📄 Updated class names: {config['names']}")

    print("\n" + "=" * 60)
    print("✅ Dataset setup complete!")
    print(f"\n📁 Your dataset is now at: {target_path}/")
    print(f"   - Total training images: {len(list((target_path / 'train/images').glob('*.*')))}")
    print(f"   - Total validation images: {len(list((target_path / 'valid/images').glob('*.*')))}")
    print(f"   - Total test images: {len(list((target_path / 'test/images').glob('*.*')))}")

    print("\n🚀 Next steps:")
    print("1. Run: python train_yolo11_baseline.py (to train baseline YOLOv11)")
    print("2. Run: python detect_with_gan.py (to test with GAN enhancement)")


if __name__ == "__main__":
    # Install opencv if needed for brightness calculation
    try:
        import cv2
    except ImportError:
        print("⚠️ OpenCV not installed. Installing...")
        import subprocess

        subprocess.check_call(['pip', 'install', 'opencv-python'])
        import cv2

    setup_gan_dataset()