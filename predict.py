"""
Prediction script for object detection using trained YOLOv8 model
Run inference on images or webcam

Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --folder path/to/images/
    python predict.py --webcam
"""

from ultralytics import YOLO
import cv2
import argparse
from pathlib import Path
import glob

def find_best_model():
    """Find the best trained model"""
    model_paths = list(Path('runs/detect').glob('*/weights/best.pt'))

    if not model_paths:
        print("ERROR: No trained model found!")
        print("Please train a model first using: python train.py")
        return None

    # Get the most recent model
    latest_model = max(model_paths, key=lambda p: p.stat().st_mtime)
    print(f"Using model: {latest_model}")
    return str(latest_model)


def predict_image(model, image_path, save=True):
    """Run prediction on a single image"""
    print(f"\nProcessing: {image_path}")

    # Run inference
    results = model(image_path, conf=0.25)  # confidence threshold 0.25

    # Get the result
    result = results[0]

    # Print detections
    if len(result.boxes) > 0:
        print(f"Detected {len(result.boxes)} object(s):")
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            print(f"  - {class_name}: {confidence:.2f}")
    else:
        print("  No objects detected")

    # Save result
    if save:
        output_dir = Path('predictions')
        output_dir.mkdir(exist_ok=True)

        # Plot and save
        annotated = result.plot()
        output_path = output_dir / Path(image_path).name
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved result to: {output_path}")

    return results


def predict_folder(model, folder_path):
    """Run prediction on all images in a folder"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []

    for ext in image_extensions:
        image_paths.extend(glob.glob(str(Path(folder_path) / ext)))

    if not image_paths:
        print(f"No images found in {folder_path}")
        return

    print(f"Found {len(image_paths)} images")

    for image_path in image_paths:
        predict_image(model, image_path)


def predict_webcam(model):
    """Run real-time prediction on webcam"""
    print("Starting webcam... Press 'q' to quit")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run inference
        results = model(frame, conf=0.25, verbose=False)

        # Plot results
        annotated = results[0].plot()

        # Display
        cv2.imshow('Object Detection', annotated)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Object Detection Prediction')
    parser.add_argument('--image', type=str, help='Path to image file')
    parser.add_argument('--folder', type=str, help='Path to folder with images')
    parser.add_argument('--webcam', action='store_true', help='Use webcam for real-time detection')
    parser.add_argument('--model', type=str, help='Path to model file (optional)')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold (default: 0.25)')

    args = parser.parse_args()

    # Find model
    if args.model:
        model_path = args.model
    else:
        model_path = find_best_model()
        if not model_path:
            return

    # Load model
    print("Loading model...")
    model = YOLO(model_path)
    print(f"Model loaded successfully!")
    print(f"Classes: {list(model.names.values())}")

    # Run prediction
    if args.image:
        predict_image(model, args.image)
    elif args.folder:
        predict_folder(model, args.folder)
    elif args.webcam:
        predict_webcam(model)
    else:
        print("Please specify --image, --folder, or --webcam")
        parser.print_help()


if __name__ == '__main__':
    main()
