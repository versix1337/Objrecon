"""
Example: How to use your trained model programmatically

This shows how to integrate the object detection model into your own Python code
"""

from ultralytics import YOLO
from pathlib import Path
import cv2


def find_latest_model():
    """Find the most recently trained model"""
    model_paths = list(Path('../runs/detect').glob('*/weights/best.pt'))
    if not model_paths:
        print("No trained model found. Please train a model first.")
        return None
    return str(max(model_paths, key=lambda p: p.stat().st_mtime))


def example_1_simple_prediction():
    """Example 1: Simple prediction on an image"""
    print("\n" + "=" * 60)
    print("Example 1: Simple Prediction")
    print("=" * 60)

    # Load model
    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)

    # Run prediction
    results = model('path/to/your/image.jpg')

    # Get first result
    result = results[0]

    # Print detections
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]
        bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

        print(f"Found {class_name} with {confidence:.2%} confidence at {bbox}")


def example_2_process_multiple_images():
    """Example 2: Process multiple images in batch"""
    print("\n" + "=" * 60)
    print("Example 2: Batch Processing")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)

    # List of images
    image_paths = [
        'image1.jpg',
        'image2.jpg',
        'image3.jpg'
    ]

    # Process all at once (faster!)
    results = model(image_paths)

    # Process results
    for i, result in enumerate(results):
        print(f"\nImage {i+1}: Found {len(result.boxes)} objects")


def example_3_custom_confidence():
    """Example 3: Using custom confidence threshold"""
    print("\n" + "=" * 60)
    print("Example 3: Custom Confidence Threshold")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)

    # Only show detections with >70% confidence
    results = model('image.jpg', conf=0.7)

    result = results[0]
    print(f"High-confidence detections: {len(result.boxes)}")


def example_4_get_bounding_boxes():
    """Example 4: Extract bounding box coordinates"""
    print("\n" + "=" * 60)
    print("Example 4: Extract Bounding Boxes")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)
    results = model('image.jpg')

    for box in results[0].boxes:
        # Different coordinate formats available:
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        xywh = box.xywh[0].tolist()  # [x_center, y_center, width, height]

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(f"Class: {model.names[class_id]}")
        print(f"  Confidence: {confidence:.2%}")
        print(f"  BBox (xyxy): {xyxy}")
        print(f"  BBox (xywh): {xywh}")


def example_5_save_annotated_image():
    """Example 5: Save image with bounding boxes drawn"""
    print("\n" + "=" * 60)
    print("Example 5: Save Annotated Image")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)
    results = model('image.jpg')

    # Get annotated image
    annotated = results[0].plot()

    # Save it
    cv2.imwrite('output_with_boxes.jpg', annotated)
    print("Saved to: output_with_boxes.jpg")


def example_6_filter_by_class():
    """Example 6: Filter detections by specific class"""
    print("\n" + "=" * 60)
    print("Example 6: Filter by Class")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)
    results = model('image.jpg')

    # Filter for specific class
    target_class = "apple"  # Change to your class name

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        if class_name == target_class:
            confidence = float(box.conf[0])
            print(f"Found {class_name} with {confidence:.2%} confidence")


def example_7_count_objects():
    """Example 7: Count objects of each class"""
    print("\n" + "=" * 60)
    print("Example 7: Count Objects")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)
    results = model('image.jpg')

    # Count objects by class
    counts = {}
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        counts[class_name] = counts.get(class_name, 0) + 1

    print("Object counts:")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")


def example_8_video_processing():
    """Example 8: Process video file"""
    print("\n" + "=" * 60)
    print("Example 8: Video Processing")
    print("=" * 60)

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)

    # Open video
    video_path = 'input_video.mp4'
    cap = cv2.VideoCapture(video_path)

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Create video writer
    out = cv2.VideoWriter(
        'output_video.mp4',
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame, verbose=False)
        annotated = results[0].plot()

        # Write frame
        out.write(annotated)

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Processed {frame_count} frames. Saved to: output_video.mp4")


def example_9_json_export():
    """Example 9: Export results as JSON"""
    print("\n" + "=" * 60)
    print("Example 9: Export to JSON")
    print("=" * 60)

    import json

    model_path = find_latest_model()
    if not model_path:
        return

    model = YOLO(model_path)
    results = model('image.jpg')

    # Build JSON structure
    detections = []
    for box in results[0].boxes:
        detection = {
            'class': model.names[int(box.cls[0])],
            'confidence': float(box.conf[0]),
            'bbox': {
                'x1': float(box.xyxy[0][0]),
                'y1': float(box.xyxy[0][1]),
                'x2': float(box.xyxy[0][2]),
                'y2': float(box.xyxy[0][3])
            }
        }
        detections.append(detection)

    # Save to JSON
    with open('detections.json', 'w') as f:
        json.dump(detections, f, indent=2)

    print("Saved to: detections.json")
    print(json.dumps(detections, indent=2))


if __name__ == '__main__':
    print("=" * 60)
    print("Object Detection Model - Usage Examples")
    print("=" * 60)

    # Run examples
    # Uncomment the ones you want to try:

    # example_1_simple_prediction()
    # example_2_process_multiple_images()
    # example_3_custom_confidence()
    # example_4_get_bounding_boxes()
    # example_5_save_annotated_image()
    # example_6_filter_by_class()
    # example_7_count_objects()
    # example_8_video_processing()
    # example_9_json_export()

    print("\nUncomment examples in the code to try them!")
