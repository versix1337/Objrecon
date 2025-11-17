# Object Recognition Trainer

A simple, easy-to-use AI object recognition system with a web-based image labeling tool. Perfect for beginners who want to train custom object detection models without complex setup.

## Features

- **Easy Image Labeling**: Web-based interface with drag-and-drop bounding boxes
- **Simple Training**: One command to train your AI model
- **Quick Predictions**: Test your model on images, folders, or webcam
- **Powered by YOLOv8**: State-of-the-art object detection

## Quick Start

### 1. Installation

```bash
# Install Python dependencies
pip install -r requirements.txt
```

### 2. Label Your Images

```bash
# Start the labeling tool
python labeling_tool.py
```

Then open your browser to `http://localhost:5000`

**How to use the labeling tool:**
1. Click "Choose Files" to upload images
2. Add class names (e.g., "cat", "dog", "person")
3. Select a class from the list
4. Click and drag on the image to draw bounding boxes
5. Annotations are saved automatically
6. Repeat for all your images

**Tips:**
- Label at least 50-100 images per class for good results
- More diverse images = better model performance
- Press Delete/Backspace to remove a bounding box

### 3. Train Your Model

```bash
# Train the AI model
python train.py
```

The script will:
- Automatically split your data into training/validation sets (80/20)
- Download a pre-trained YOLOv8 model
- Fine-tune it on your labeled images
- Save the best model to `runs/detect/object_detection_model/weights/best.pt`

**Training typically takes:**
- CPU: 30-60 minutes
- GPU: 5-15 minutes

### 4. Make Predictions

```bash
# Predict on a single image
python predict.py --image path/to/image.jpg

# Predict on all images in a folder
python predict.py --folder path/to/images/

# Real-time webcam detection
python predict.py --webcam
```

Results are saved to the `predictions/` folder.

## Project Structure

```
Objrecon/
├── labeling_tool.py       # Web-based image labeling interface
├── train.py               # Model training script
├── predict.py             # Inference/prediction script
├── requirements.txt       # Python dependencies
├── dataset/
│   ├── images/           # Your uploaded images
│   ├── labels/           # Annotation files (YOLO format)
│   ├── classes.txt       # List of class names
│   ├── train/            # Training set (auto-generated)
│   └── val/              # Validation set (auto-generated)
├── runs/                 # Training outputs and model weights
├── predictions/          # Prediction results
├── templates/            # HTML templates for labeling tool
└── static/               # Static files
```

## Advanced Usage

### Custom Training Parameters

```python
# Edit train.py to customize:
train_model(
    epochs=100,          # More epochs = longer training
    image_size=640,      # Larger = better accuracy, slower
    batch_size=16        # Adjust based on your GPU memory
)
```

### Different Model Sizes

YOLOv8 comes in different sizes. Edit `train.py` line 90:

```python
# Faster, less accurate:
model = YOLO('yolov8n.pt')  # Nano (default)

# Balanced:
model = YOLO('yolov8s.pt')  # Small

# More accurate, slower:
model = YOLO('yolov8m.pt')  # Medium
model = YOLO('yolov8l.pt')  # Large
model = YOLO('yolov8x.pt')  # Extra Large
```

### Adjust Confidence Threshold

```bash
# Only show detections with >50% confidence
python predict.py --image test.jpg --conf 0.5
```

## Troubleshooting

### "No labeled images found"
- Make sure you've labeled at least one image using the labeling tool
- Check that images and labels exist in `dataset/images/` and `dataset/labels/`

### "No classes defined"
- Add at least one class using the labeling tool's "Classes" panel

### Training is slow
- Reduce batch size in `train.py`
- Reduce image size to 416 or 320
- Use a smaller model (yolov8n.pt)
- Use a GPU if available

### Out of memory error
- Reduce batch_size in `train.py` (try 8, 4, or 2)
- Reduce image_size to 416 or 320

### Poor detection accuracy
- Label more images (aim for 100+ per class)
- Label diverse images (different angles, lighting, backgrounds)
- Train for more epochs
- Use a larger model

## Tips for Best Results

1. **Data Quality**
   - Label accurately with tight bounding boxes
   - Include diverse examples (different angles, lighting, sizes)
   - Balance your classes (similar number of examples per class)

2. **Training**
   - Start with 50 epochs and adjust based on results
   - Watch for overfitting (validation loss increases)
   - Use early stopping (built-in)

3. **Testing**
   - Test on completely new images (not in your training set)
   - Adjust confidence threshold based on your needs
   - Higher threshold = fewer false positives, may miss some objects

## Example Workflow

```bash
# 1. Start labeling tool
python labeling_tool.py

# 2. In browser (http://localhost:5000):
#    - Upload 100 images
#    - Add classes: "cat", "dog"
#    - Label all images

# 3. Train model
python train.py

# 4. Test on new images
python predict.py --image test_cat.jpg

# 5. Try real-time detection
python predict.py --webcam
```

## Data Format

Annotations are saved in YOLO format:
- Each image has a corresponding `.txt` file
- Each line: `class_id x_center y_center width height`
- All values are normalized (0-1)

Example `dataset/labels/image1.txt`:
```
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.15 0.2
```

## Requirements

- Python 3.8+
- 4GB+ RAM
- GPU recommended but not required

## Credits

Built with:
- [YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection model
- [Flask](https://flask.palletsprojects.com/) - Web framework
- [OpenCV](https://opencv.org/) - Image processing

## License

MIT License - Feel free to use for any purpose!
