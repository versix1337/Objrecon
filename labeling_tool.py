"""
Simple web-based image labeling tool for object detection
Usage: python labeling_tool.py
Then open http://localhost:5000 in your browser
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import json
from pathlib import Path
from PIL import Image

app = Flask(__name__)

# Configuration
DATASET_DIR = Path('dataset')
IMAGES_DIR = DATASET_DIR / 'images'
LABELS_DIR = DATASET_DIR / 'labels'
UPLOAD_FOLDER = IMAGES_DIR
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

# Ensure directories exist
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Store class names
CLASSES_FILE = DATASET_DIR / 'classes.txt'


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_classes():
    """Load class names from file"""
    if CLASSES_FILE.exists():
        with open(CLASSES_FILE, 'r') as f:
            return [line.strip() for line in f if line.strip()]
    return []


def save_classes(classes):
    """Save class names to file"""
    with open(CLASSES_FILE, 'w') as f:
        for cls in classes:
            f.write(f"{cls}\n")


@app.route('/')
def index():
    """Main labeling interface"""
    images = sorted([f for f in os.listdir(IMAGES_DIR) if allowed_file(f)])
    classes = get_classes()
    return render_template('labeling.html', images=images, classes=classes)


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle image upload"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    files = request.files.getlist('file')
    uploaded = []

    for file in files:
        if file and allowed_file(file.filename):
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            uploaded.append(filename)

    return jsonify({'success': True, 'files': uploaded})


@app.route('/images/<filename>')
def get_image(filename):
    """Serve images"""
    return send_from_directory(IMAGES_DIR, filename)


@app.route('/get_annotations/<image_name>')
def get_annotations(image_name):
    """Get existing annotations for an image"""
    label_file = LABELS_DIR / f"{Path(image_name).stem}.txt"

    annotations = []
    if label_file.exists():
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id, x_center, y_center, width, height = map(float, parts)
                    annotations.append({
                        'class_id': int(class_id),
                        'x_center': x_center,
                        'y_center': y_center,
                        'width': width,
                        'height': height
                    })

    return jsonify({'annotations': annotations})


@app.route('/save_annotations', methods=['POST'])
def save_annotations():
    """Save annotations in YOLO format"""
    data = request.json
    image_name = data['image_name']
    annotations = data['annotations']

    label_file = LABELS_DIR / f"{Path(image_name).stem}.txt"

    # Write annotations in YOLO format: class_id x_center y_center width height (normalized)
    with open(label_file, 'w') as f:
        for ann in annotations:
            f.write(f"{ann['class_id']} {ann['x_center']} {ann['y_center']} {ann['width']} {ann['height']}\n")

    return jsonify({'success': True})


@app.route('/add_class', methods=['POST'])
def add_class():
    """Add a new class"""
    data = request.json
    class_name = data['class_name'].strip()

    if not class_name:
        return jsonify({'error': 'Class name cannot be empty'}), 400

    classes = get_classes()
    if class_name not in classes:
        classes.append(class_name)
        save_classes(classes)

    return jsonify({'success': True, 'classes': classes})


@app.route('/delete_class', methods=['POST'])
def delete_class():
    """Delete a class"""
    data = request.json
    class_name = data['class_name'].strip()

    classes = get_classes()
    if class_name in classes:
        classes.remove(class_name)
        save_classes(classes)

    return jsonify({'success': True, 'classes': classes})


@app.route('/get_image_size/<image_name>')
def get_image_size(image_name):
    """Get image dimensions"""
    image_path = IMAGES_DIR / image_name
    if image_path.exists():
        with Image.open(image_path) as img:
            return jsonify({'width': img.width, 'height': img.height})
    return jsonify({'error': 'Image not found'}), 404


@app.route('/stats')
def stats():
    """Get dataset statistics"""
    images = [f for f in os.listdir(IMAGES_DIR) if allowed_file(f)]
    labels = [f for f in os.listdir(LABELS_DIR) if f.endswith('.txt')]
    classes = get_classes()

    return jsonify({
        'total_images': len(images),
        'labeled_images': len(labels),
        'unlabeled_images': len(images) - len(labels),
        'total_classes': len(classes)
    })


if __name__ == '__main__':
    print("=" * 60)
    print("Image Labeling Tool Starting...")
    print("=" * 60)
    print("Open your browser and go to: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
