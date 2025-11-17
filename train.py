"""
Training script for object detection using YOLOv8
This script automatically prepares your dataset and trains a model

Usage: python train.py
"""

from ultralytics import YOLO
import yaml
from pathlib import Path
import shutil
import random

def prepare_dataset():
    """Prepare dataset in YOLO format and split into train/val"""
    print("Preparing dataset...")

    dataset_dir = Path('dataset')
    images_dir = dataset_dir / 'images'
    labels_dir = dataset_dir / 'labels'

    # Get all labeled images
    labeled_images = []
    for label_file in labels_dir.glob('*.txt'):
        image_name = label_file.stem
        # Check for common image extensions
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            img_path = images_dir / f"{image_name}{ext}"
            if img_path.exists():
                labeled_images.append((img_path, label_file))
                break

    if len(labeled_images) == 0:
        print("ERROR: No labeled images found!")
        print("Please label some images using the labeling tool first.")
        return False

    print(f"Found {len(labeled_images)} labeled images")

    # Shuffle for random split
    random.shuffle(labeled_images)

    # Split 80/20 train/val
    split_idx = int(len(labeled_images) * 0.8)
    train_images = labeled_images[:split_idx]
    val_images = labeled_images[split_idx:]

    print(f"Train: {len(train_images)}, Val: {len(val_images)}")

    # Create directories
    for split in ['train', 'val']:
        (dataset_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    # Copy files
    def copy_files(file_list, split):
        for img_path, label_path in file_list:
            # Copy image
            shutil.copy(img_path, dataset_dir / split / 'images' / img_path.name)
            # Copy label
            shutil.copy(label_path, dataset_dir / split / 'labels' / label_path.name)

    print("Copying files...")
    copy_files(train_images, 'train')
    copy_files(val_images, 'val')

    print("Dataset preparation complete!")
    return True


def create_yaml_config():
    """Create YAML configuration file for YOLO"""
    print("Creating configuration file...")

    dataset_dir = Path('dataset')
    classes_file = dataset_dir / 'classes.txt'

    # Read class names
    if not classes_file.exists():
        print("ERROR: classes.txt not found!")
        print("Please add at least one class using the labeling tool.")
        return False

    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]

    if len(classes) == 0:
        print("ERROR: No classes defined!")
        print("Please add at least one class using the labeling tool.")
        return False

    print(f"Classes: {classes}")

    # Create YAML config
    config = {
        'path': str(dataset_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': len(classes),
        'names': classes
    }

    config_path = dataset_dir / 'data.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"Configuration saved to {config_path}")
    return True


def train_model(epochs=50, image_size=640, batch_size=16):
    """Train YOLOv8 model"""
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)

    # Load a pretrained YOLOv8 model (nano version for faster training)
    # Options: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
    model = YOLO('yolov8n.pt')

    # Train the model
    results = model.train(
        data='dataset/data.yaml',
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        name='object_detection_model',
        patience=20,  # Early stopping patience
        save=True,
        plots=True,  # Generate training plots
        verbose=True
    )

    print("=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model saved to: runs/detect/object_detection_model/weights/best.pt")
    print(f"Training plots saved to: runs/detect/object_detection_model/")

    return results


if __name__ == '__main__':
    print("=" * 60)
    print("Object Detection Model Training")
    print("=" * 60)

    # Step 1: Prepare dataset
    if not prepare_dataset():
        exit(1)

    print()

    # Step 2: Create YAML config
    if not create_yaml_config():
        exit(1)

    print()

    # Step 3: Train model
    print("Configuration:")
    print("- Model: YOLOv8 Nano (fastest)")
    print("- Epochs: 50 (will stop early if no improvement)")
    print("- Image size: 640x640")
    print("- Batch size: 16")
    print()

    response = input("Start training? (y/n): ")
    if response.lower() == 'y':
        train_model(epochs=50, image_size=640, batch_size=16)
    else:
        print("Training cancelled")
