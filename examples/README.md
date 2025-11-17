# Usage Examples

This directory contains example code showing how to use your trained model in different scenarios.

## Available Examples

### `use_model_programmatically.py`

Shows 9 different ways to use your model:

1. **Simple Prediction** - Basic object detection on an image
2. **Batch Processing** - Process multiple images at once
3. **Custom Confidence** - Adjust confidence threshold
4. **Extract Bounding Boxes** - Get coordinate information
5. **Save Annotated Images** - Save images with boxes drawn
6. **Filter by Class** - Only detect specific objects
7. **Count Objects** - Count how many of each object
8. **Video Processing** - Process video files frame-by-frame
9. **JSON Export** - Export results as JSON data

## How to Use

1. Train your model first using `train.py`
2. Edit the example script to point to your test images
3. Run the examples:

```bash
cd examples
python use_model_programmatically.py
```

## Quick Integration

To use your model in your own Python code:

```python
from ultralytics import YOLO

# Load your trained model
model = YOLO('../runs/detect/object_detection_model/weights/best.pt')

# Run prediction
results = model('your_image.jpg')

# Process results
for box in results[0].boxes:
    class_name = model.names[int(box.cls[0])]
    confidence = float(box.conf[0])
    print(f"Found {class_name} with {confidence:.2%} confidence")
```

That's it!
