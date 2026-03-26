import os
from pathlib import Path

print("=" * 60)
print("📁 Checking Downloaded PKLot Dataset Structure")
print("=" * 60)

# Check current directory
base_path = Path(".")

# Look for PKLot dataset folders
possible_folders = [d for d in base_path.iterdir() if d.is_dir() and ('pklot' in d.name.lower() or 'PKLot' in d.name)]

if not possible_folders:
    print("❌ No PKLot dataset folder found!")
    print("   Please make sure you extracted the Roboflow download to this directory")
    print("   Current files:")
    for item in base_path.iterdir():
        print(f"   - {item.name}")
    exit()

for folder in possible_folders:
    print(f"\n📂 Found: {folder.name}/")

    # Check structure
    for split in ['train', 'valid', 'test']:
        split_path = folder / split
        if split_path.exists():
            images_path = split_path / 'images'
            labels_path = split_path / 'labels'

            img_count = len(list(images_path.glob("*.*"))) if images_path.exists() else 0
            lbl_count = len(list(labels_path.glob("*.txt"))) if labels_path.exists() else 0

            print(f"   {split}:")
            print(f"      Images: {img_count}")
            print(f"      Labels: {lbl_count}")

    # Check for data.yaml
    data_yaml = folder / 'data.yaml'
    if data_yaml.exists():
        print(f"\n✅ data.yaml found at: {data_yaml}")
        with open(data_yaml, 'r') as f:
            print(f"\n📄 data.yaml content:")
            print(f.read())