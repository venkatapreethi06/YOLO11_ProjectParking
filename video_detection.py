import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from lightweight_weather_gan import WeatherEnhancer
from datetime import datetime
import time


class WeatherRobustParkingDetector:
    """
    Complete weather-robust parking detection system
    Supports both image and video detection (without GUI)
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

    def draw_boxes_no_labels(self, image, boxes, class_ids, confidences, thickness=3):
        """
        Draw bounding boxes WITHOUT text labels
        🟢 Green for empty slots
        🔴 Red for occupied slots
        """
        result_img = image.copy()

        for box, cls_id, conf in zip(boxes, class_ids, confidences):
            # Get coordinates
            x1, y1, x2, y2 = map(int, box)

            # Set color: Green for empty (0), Red for occupied (1)
            color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)

            # Draw bounding box
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, thickness)

        return result_img

    def _add_info_panel(self, image, weather, enhanced, total, empty, occupied, fps=None, frame_num=None):
        """Add information panel with counts"""
        # Background
        panel_height = 130
        if fps is not None:
            panel_height = 160
        if frame_num is not None:
            panel_height = 190
        cv2.rectangle(image, (5, 5), (400, panel_height), (0, 0, 0), -1)
        cv2.rectangle(image, (5, 5), (400, panel_height), (255, 255, 255), 1)

        # Title
        cv2.putText(image, "PARKING DETECTION", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Weather
        weather_color = (0, 255, 255) if weather != 'clear' else (0, 255, 0)
        cv2.putText(image, f"Weather: {weather.upper()}", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, weather_color, 1)

        # Enhancement status
        y_offset = 75
        if enhanced:
            cv2.putText(image, "Enhancement: ACTIVE", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            y_offset += 25

        # FPS display (for video)
        if fps is not None:
            cv2.putText(image, f"FPS: {fps:.1f}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
            y_offset += 25

        # Frame number
        if frame_num is not None:
            cv2.putText(image, f"Frame: {frame_num}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            y_offset += 25

        # Counters with color coding
        cv2.putText(image, f"Total: {total}", (10, y_offset + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image, f"Empty: {empty}", (140, y_offset + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, f"Occupied: {occupied}", (250, y_offset + 5),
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

    def detect_image(self, image_path, enhance=True, save_path=None):
        """
        Detect parking slots in a single image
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

                # Draw boxes without text labels
                annotated = self.draw_boxes_no_labels(processed, xyxy, class_ids, confidences)

                # Add info panel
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

    def detect_video(self, video_path=0, enhance=True, output_path=None):
        """
        Detect parking slots in video (no display, just processing)
        Args:
            video_path: 0 for webcam, or path to video file
            enhance: Apply weather enhancement
            output_path: Path to save output video
        """
        # Clean video path
        if video_path != 0:
            video_path = str(video_path).strip().strip('"').strip("'")

        # Open video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video source: {video_path}")
            return

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # If webcam, set default fps
        if video_path == 0:
            fps = 20
            print(f"\n📷 Webcam detected")

        print(f"\n🎥 Video Properties:")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps:.1f}")

        # Create video writer if output path provided
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"📹 Saving output to: {output_path}")

        # FPS calculation variables
        fps_start_time = time.time()
        fps_frame_count = 0
        current_fps = 0

        frame_count = 0
        total_empty = 0
        total_occupied = 0
        total_slots = 0

        print("\n🔍 Starting video detection...")
        print("   Processing frames (press Ctrl+C to stop)")

        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("\n🏁 Video ended")
                    break

                frame_count += 1

                # Calculate FPS
                fps_frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    current_fps = fps_frame_count / elapsed
                    fps_frame_count = 0
                    fps_start_time = time.time()

                # Analyze weather
                weather, weather_conf = self.analyze_weather(frame)

                # Apply enhancement if needed
                enhancement_applied = False
                if enhance and weather != 'clear':
                    processed = self.weather_enhancer.enhance(frame, weather)
                    enhancement_applied = True
                else:
                    processed = frame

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

                        # Update running totals
                        total_empty += empty_count
                        total_occupied += occupied_count
                        total_slots += total

                        # Draw boxes without text labels
                        annotated = self.draw_boxes_no_labels(processed, xyxy, class_ids, confidences)

                        # Add info panel with FPS
                        self._add_info_panel(annotated, weather, enhancement_applied,
                                             total, empty_count, occupied_count,
                                             current_fps, frame_count)

                        # Write frame to video
                        if video_writer:
                            video_writer.write(annotated)

                # Print progress every 100 frames
                if frame_count % 100 == 0:
                    avg_empty = total_empty / frame_count
                    avg_occupied = total_occupied / frame_count
                    print(
                        f"Frame {frame_count}: 🟢 Empty: {avg_empty:.1f}/frame | 🔴 Occupied: {avg_occupied:.1f}/frame | FPS: {current_fps:.1f}")

        except KeyboardInterrupt:
            print("\n🛑 Detection stopped by user")

        finally:
            # Clean up
            cap.release()
            if video_writer:
                video_writer.release()

            # Print final summary
            if frame_count > 0:
                print("\n" + "=" * 60)
                print("📊 VIDEO DETECTION SUMMARY")
                print("=" * 60)
                print(f"Total Frames Processed: {frame_count}")
                print(f"Total Slots Detected: {total_slots}")
                print(f"Average Empty Slots: {total_empty / frame_count:.1f} per frame 🟢")
                print(f"Average Occupied Slots: {total_occupied / frame_count:.1f} per frame 🔴")
                print(f"Average Occupancy Rate: {(total_occupied / total_slots) * 100:.1f}%")
                if output_path:
                    print(f"\n📹 Output video saved to: {output_path}")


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
    print("2. Detect on video file")
    print("3. Compare with/without enhancement (image)")
    print("4. Test on multiple images")

    choice = input("\nSelect option (1-4): ").strip()

    if choice == '1':
        # Image detection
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

        result, counts = detector.detect_image(image_path, enhance=True)

        if result is not None:
            print(f"\n✅ Detection complete! Check the saved image file.")

    elif choice == '2':
        # Video file detection
        video_path = input("Enter video file path: ").strip()
        video_path = video_path.strip().strip('"').strip("'")

        if not Path(video_path).exists():
            print(f"❌ Video file not found: {video_path}")
            return

        output_path = input("Enter output video path (or press Enter for auto-generate): ").strip()
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"output_video_{timestamp}.mp4"

        detector.detect_video(video_path, enhance=True, output_path=output_path)

    elif choice == '3':
        # Compare with/without enhancement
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

    elif choice == '4':
        # Test on multiple images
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
                _, counts = detector.detect_image(str(img), enhance=True)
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