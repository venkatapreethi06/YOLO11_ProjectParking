import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from lightweight_weather_gan import WeatherEnhancer
import matplotlib.pyplot as plt
from datetime import datetime


class WeatherRobustParkingDetector:
    """
    Complete weather-robust parking detection system
    """

    def __init__(self, model_path=None, use_gan=False):
        print("=" * 60)
        print("🌤️ Weather-Robust Parking Detection System")
        print("=" * 60)

        # Load YOLOv11 model
        self.load_model(model_path)

        # Initialize weather enhancer
        self.weather_enhancer = WeatherEnhancer(use_gan=use_gan)
        self.use_gan = use_gan

        # Class names
        self.class_names = ['empty', 'occupied']

        print(f"\n✅ System ready!")
        print(f"   GAN Enhancement: {'ON' if use_gan else 'OFF'}")
        print(f"   Model: {self.model_path}")

    def load_model(self, model_path):
        """Load YOLOv11 model"""
        trained_model_paths = [
            "parking_detection/enhanced_yolo11/weights/best.pt",
            "parking_detection/baseline_yolo11/weights/best.pt",
            "parking_detection/yolo11_pklot/weights/best.pt",
            "runs/detect/parking_detection/enhanced_yolo11/weights/best.pt",
            "C:/Users/naras/runs/detect/parking_detection/enhanced_yolo11/weights/best.pt",
        ]

        if model_path and Path(model_path).exists():
            self.model = YOLO(str(model_path))
            self.model_path = str(model_path)
            print(f"✅ Loaded model from: {model_path}")
            return

        for path in trained_model_paths:
            if Path(path).exists():
                self.model = YOLO(str(path))
                self.model_path = str(path)
                print(f"✅ Loaded trained model from: {path}")
                return

        print("⚠️ No trained model found. Using base YOLOv11 model.")
        self.model = YOLO("yolo11n.pt")
        self.model_path = "base_yolo11n.pt"

    def analyze_weather(self, image):
        """Analyze weather conditions from image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(gray)
        contrast = np.std(gray)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        if brightness < 80:
            return 'night', 0.85
        elif laplacian_var > 600:
            return 'rainy', 0.75
        elif contrast < 35 and brightness > 100:
            return 'foggy', 0.70
        elif brightness < 120 and contrast < 45:
            return 'cloudy', 0.65
        else:
            return 'clear', 0.90

    def draw_boxes_no_labels(self, image, boxes, class_ids, confidences):
        """
        Draw bounding boxes WITHOUT text labels
        Only colored boxes: Green for empty, Red for occupied
        """
        result_img = image.copy()

        for box, cls_id, conf in zip(boxes, class_ids, confidences):
            # Get coordinates
            x1, y1, x2, y2 = map(int, box)

            # Set color: Green for empty (0), Red for occupied (1)
            color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)

            # Draw bounding box only (no text)
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 3)

        return result_img

    def detect(self, image_path, enhance=True, save_path=None):
        """
        Detect parking slots with optional weather enhancement
        """
        # Clean the image path
        image_path = image_path.strip().strip('"').strip("'")

        # Check if path exists
        if not Path(image_path).exists():
            print(f"❌ Image not found: {image_path}")
            return None, None

        # Read image
        original = cv2.imread(image_path)
        if original is None:
            print(f"❌ Cannot read image: {image_path}")
            return None, None

        # Analyze weather
        weather, weather_conf = self.analyze_weather(original)
        print(f"\n🌤️ Weather: {weather.upper()} (confidence: {weather_conf:.2f})")

        # Apply enhancement if needed
        enhancement_applied = False
        if enhance and weather != 'clear':
            print(f"🔧 Applying enhancement for {weather} condition...")
            processed = self.weather_enhancer.enhance(original, weather)
            enhancement_applied = True
        else:
            processed = original

        # Run detection
        results = self.model.predict(processed, conf=0.5, verbose=False)

        # Process results
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes
                class_ids = boxes.cls.int().tolist()
                confidences = boxes.conf.tolist()
                xyxy = boxes.xyxy.cpu().numpy()

                # Count slots
                empty_count = class_ids.count(0)
                occupied_count = class_ids.count(1)
                total = empty_count + occupied_count

                # Draw boxes WITHOUT text labels
                annotated = self.draw_boxes_no_labels(processed, xyxy, class_ids, confidences)

                # Add info panel (counts only)
                self._add_info_panel(annotated, weather, enhancement_applied,
                                     total, empty_count, occupied_count)

                # Generate filename if not provided
                if save_path is None:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = f"detection_result_{timestamp}.jpg"

                # Save image
                cv2.imwrite(save_path, annotated)
                print(f"✅ Saved result to: {save_path}")

                if enhancement_applied:
                    enhanced_path = save_path.replace('.jpg', '_enhanced.jpg')
                    cv2.imwrite(enhanced_path, processed)
                    print(f"📸 Saved enhanced image to: {enhanced_path}")

                # Print summary
                self._print_summary(total, empty_count, occupied_count,
                                    weather, enhancement_applied)

                return annotated, {
                    'total': total,
                    'empty': empty_count,
                    'occupied': occupied_count,
                    'weather': weather,
                    'enhanced': enhancement_applied
                }

        print("⚠️ No detections found!")
        return None, None

    def _add_info_panel(self, image, weather, enhanced, total, empty, occupied):
        """Add information panel (counts only, no individual labels)"""
        # Background
        cv2.rectangle(image, (5, 5), (400, 130), (0, 0, 0), -1)
        cv2.rectangle(image, (5, 5), (400, 130), (255, 255, 255), 1)

        # Title
        cv2.putText(image, "PARKING DETECTION", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Weather
        weather_color = (0, 255, 255) if weather != 'clear' else (0, 255, 0)
        cv2.putText(image, f"Weather: {weather.upper()}", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, weather_color, 1)

        # Enhancement status
        if enhanced:
            cv2.putText(image, "Enhancement: ACTIVE", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Counters - Only these numbers show
        cv2.putText(image, f"Total: {total}", (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image, f"Empty: {empty}", (140, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, f"Occupied: {occupied}", (250, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    def _print_summary(self, total, empty, occupied, weather, enhanced):
        """Print summary"""
        print(f"\n📊 Detection Results:")
        print(f"   {'=' * 40}")
        print(f"   Total Parking Slots: {total}")
        print(f"   Empty Slots: {empty} 🟢")
        print(f"   Occupied Slots: {occupied} 🔴")
        print(f"   Occupancy Rate: {(occupied / total) * 100:.1f}%")
        print(f"   Weather Condition: {weather.upper()}")
        print(f"   Enhancement Applied: {'YES ✅' if enhanced else 'NO'}")

    def compare(self, image_path):
        """Compare with and without enhancement"""
        image_path = image_path.strip().strip('"').strip("'")

        print("\n" + "=" * 60)
        print("📊 COMPARISON: With vs Without Enhancement")
        print("=" * 60)

        # Without enhancement
        print("\n🔍 Detecting WITHOUT enhancement...")
        _, counts_no = self.detect(image_path, enhance=False, save_path="output_no_enhance.jpg")

        # With enhancement
        print("\n🔍 Detecting WITH enhancement...")
        _, counts_yes = self.detect(image_path, enhance=True, save_path="output_with_enhance.jpg")

        if counts_no and counts_yes:
            print("\n" + "=" * 60)
            print("📈 COMPARISON RESULTS")
            print("=" * 60)
            print(f"{'Metric':<15} {'Without':<12} {'With':<12} {'Change':<10}")
            print("-" * 49)
            print(f"{'Total':<15} {counts_no['total']:<12} {counts_yes['total']:<12} {'-':<10}")
            print(f"{'Empty':<15} {counts_no['empty']:<12} {counts_yes['empty']:<12} "
                  f"{counts_yes['empty'] - counts_no['empty']:+d}")
            print(f"{'Occupied':<15} {counts_no['occupied']:<12} {counts_yes['occupied']:<12} "
                  f"{counts_yes['occupied'] - counts_no['occupied']:+d}")

            print(f"\n📁 Check the saved images:")
            print(f"   - output_no_enhance.jpg (without enhancement)")
            print(f"   - output_with_enhance.jpg (with enhancement)")


def main():
    """Main function"""
    print("🔍 Looking for trained model...")

    model_path = None
    possible_paths = [
        "parking_detection/enhanced_yolo11/weights/best.pt",
        "C:/Users/naras/runs/detect/parking_detection/enhanced_yolo11/weights/best.pt",
    ]

    for path in possible_paths:
        if Path(path).exists():
            model_path = path
            print(f"✅ Found trained model at: {path}")
            break

    if model_path is None:
        print("⚠️ Trained model not found. Using base model.")

    detector = WeatherRobustParkingDetector(model_path=model_path, use_gan=False)

    print("\n📌 Options:")
    print("1. Detect on a single image")
    print("2. Compare with/without enhancement")
    print("3. Test on multiple images")

    choice = input("\nSelect option (1-3): ").strip()

    if choice == '1':
        image_path = input("Enter image path (or press Enter for test): ").strip()
        image_path = image_path.strip().strip('"').strip("'")

        if not image_path:
            test_paths = [
                Path("./PKLot_GAN/test/images"),
                Path("./PKLot/test/images"),
                Path("./PKLot.v1-raw.yolov8/test/images"),
            ]
            test_images = []
            for path in test_paths:
                if path.exists():
                    test_images = list(path.glob("*.jpg"))
                    if test_images:
                        break

            if test_images:
                image_path = str(test_images[0])
                print(f"Using test image: {image_path}")
            else:
                print("No test images found!")
                return

        result, counts = detector.detect(image_path, enhance=True)

        if result is not None:
            print(f"\n✅ Detection complete! Check the saved image file.")

            try:
                view = input("\nDo you want to view the image using matplotlib? (y/n): ").lower()
                if view == 'y':
                    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                    plt.figure(figsize=(12, 8))
                    plt.imshow(result_rgb)
                    plt.axis('off')
                    plt.title(f"Parking Detection | Empty: {counts['empty']} | Occupied: {counts['occupied']}")
                    plt.show()
            except:
                print("Cannot display image. Please check the saved file.")

    elif choice == '2':
        image_path = input("Enter image path: ").strip()
        image_path = image_path.strip().strip('"').strip("'")

        if not image_path:
            test_paths = [Path("./PKLot_GAN/test/images"), Path("./PKLot/test/images"),
                          Path("./PKLot.v1-raw.yolov8/test/images")]
            for path in test_paths:
                if path.exists():
                    test_images = list(path.glob("*.jpg"))
                    if test_images:
                        image_path = str(test_images[0])
                        break

        if image_path:
            detector.compare(image_path)
        else:
            print("No test images found!")

    elif choice == '3':
        test_path = Path("./PKLot_GAN/test/images")
        if not test_path.exists():
            test_path = Path("./PKLot/test/images")
        if not test_path.exists():
            test_path = Path("./PKLot.v1-raw.yolov8/test/images")

        if test_path.exists():
            test_images = list(test_path.glob("*.jpg"))[:5]
            print(f"\n🔍 Testing on {len(test_images)} images...")

            results = []
            for i, img in enumerate(test_images):
                print(f"\n--- [{i + 1}/{len(test_images)}] {img.name} ---")
                _, counts = detector.detect(str(img), enhance=True)
                if counts:
                    results.append(counts)

            if results:
                total_slots = sum(r['total'] for r in results)
                total_empty = sum(r['empty'] for r in results)
                total_occupied = sum(r['occupied'] for r in results)

                print("\n" + "=" * 60)
                print("📊 SUMMARY REPORT")
                print("=" * 60)
                print(f"Images Processed: {len(results)}")
                print(f"Total Slots Detected: {total_slots}")
                print(f"Total Empty Slots: {total_empty} 🟢")
                print(f"Total Occupied Slots: {total_occupied} 🔴")
                print(f"Overall Occupancy Rate: {(total_occupied / total_slots) * 100:.1f}%")
        else:
            print("No test images found!")


if __name__ == "__main__":
    main()