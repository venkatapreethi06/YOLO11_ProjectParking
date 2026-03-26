import os
import shutil
from pathlib import Path


def fix_pklot_structure():
    """
    Reorganize PKLot dataset into YOLO-compatible structure
    Creates images/ and labels/ folders
    """

    print("=" * 60)
    print("🔄 Fixing PKLot Dataset Structure")
    print("=" * 60)

    base_path = Path("./PKLot")

    for folder in ['train', 'valid', 'test']:
        folder_path = base_path / folder

        if not folder_path.exists():
            print(f"❌ {folder} folder not found!")
            continue

        print(f"\n📂 Processing {folder}/...")

        # Create images and labels folders
        images_folder = folder_path / "images"
        labels_folder = folder_path / "labels"

        images_folder.mkdir(exist_ok=True)
        labels_folder.mkdir(exist_ok=True)

        # Move all images to images folder
        image_files = list(folder_path.glob("*.jpg")) + list(folder_path.glob("*.png"))

        moved_count = 0
        for img in image_files:
            dest = images_folder / img.name
            if not dest.exists():
                shutil.move(str(img), str(dest))
                moved_count += 1

        print(f"   ✅ Moved {moved_count} images to {folder}/images/")

        # Check if any labels exist (from Roboflow download)
        label_files = list(folder_path.glob("*.txt"))
        if label_files:
            for lbl in label_files:
                dest = labels_folder / lbl.name
                shutil.move(str(lbl), str(dest))
            print(f"   ✅ Moved {len(label_files)} labels to {folder}/labels/")
        else:
            print(f"   ⚠️  No label files found in {folder}/")
            print(f"   📝 You need to add YOLO annotations to {folder}/labels/")

    print("\n" + "=" * 60)
    print("✅ Structure fixed!")
    print("\nNew structure:")
    print("PKLot/")
    print("  ├── train/")
    print("  │   ├── images/  (8,691 images)")
    print("  │   └── labels/  (add label files here)")
    print("  ├── valid/")
    print("  │   ├── images/  (2,483 images)")
    print("  │   └── labels/  (add label files here)")
    print("  └── test/")
    print("      ├── images/  (1,242 images)")
    print("      └── labels/  (add label files here)")


def download_pklot_labels():
    """
    Instructions to download PKLot with YOLO annotations
    """
    print("\n" + "=" * 60)
    print("📥 How to Get PKLot with YOLO Annotations")
    print("=" * 60)
    print("\nSince you have images but no labels, you need to:")
    print("\nOption 1: Download from Roboflow (Recommended)")
    print("   1. Go to: https://public.roboflow.com/object-detection/pklot")
    print("   2. Click 'Download Dataset'")
    print("   3. Select 'YOLOv8' format")
    print("   4. Download and extract")
    print("   5. Copy the label files to your folders")
    print("\nOption 2: Download from Hugging Face")
    print("   1. Visit: https://huggingface.co/datasets/Voxel51/PKLot")
    print("   2. Use the dataset with FiftyOne library")
    print("\nOption 3: Manual Annotation")
    print("   1. Install labelImg: pip install labelImg")
    print("   2. Run: labelImg")
    print("   3. Manually annotate each parking slot")
    print("   4. This is time-consuming for 12,416 images!")


if __name__ == "__main__":
    fix_pklot_structure()

    print("\n" + "=" * 60)
    response = input("Do you need help getting label files? (y/n): ")
    if response.lower() == 'y':
        download_pklot_labels()