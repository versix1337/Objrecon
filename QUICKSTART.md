# Quick Start Guide

Get started with your object recognition AI in 5 minutes!

## Step 1: Install (30 seconds)

```bash
pip install -r requirements.txt
```

## Step 2: Label Images (2-3 minutes)

```bash
python labeling_tool.py
```

Open http://localhost:5000 in your browser and:

1. **Upload images**: Click "Choose Files" and select 10-20 images
2. **Add a class**: Type a name (e.g., "apple") and click "Add"
3. **Draw boxes**: Click and drag on objects in each image
4. **Done!** Annotations save automatically

## Step 3: Train (5-15 minutes)

```bash
python train.py
```

Press `y` when prompted. Training will take:
- **With GPU**: 5-10 minutes
- **Without GPU**: 10-15 minutes

## Step 4: Test Your Model

```bash
# Test on an image
python predict.py --image path/to/test_image.jpg

# Try real-time webcam detection
python predict.py --webcam
```

## That's it!

You now have a working AI object detector!

## Next Steps

- Label more images (100+ recommended for production use)
- Try different objects
- Adjust confidence threshold: `--conf 0.5`
- Read the full [README.md](README.md) for advanced options

## Example Use Cases

- **Inventory counting**: Count products on shelves
- **Quality control**: Detect defects in manufacturing
- **Wildlife monitoring**: Identify animals in camera traps
- **Sports analysis**: Track players and balls
- **Safety**: Detect PPE (hard hats, safety vests)
- **Agriculture**: Identify crops, pests, or diseases

## Tips for Quick Testing

Start with objects that are:
- ✅ Visually distinct
- ✅ Easy to photograph
- ✅ Available in quantity

Examples:
- Coffee mugs
- Books
- Fruits
- Toys
- Electronics

Avoid (for first test):
- ❌ Very small objects
- ❌ Transparent objects
- ❌ Objects that blend into background

## Troubleshooting

### Labeling tool won't start
```bash
# Make sure Flask is installed
pip install flask
```

### Training fails
```bash
# Make sure you labeled at least one image
# Make sure you added at least one class
```

### Can't find model
```bash
# Make sure training completed successfully
# Check runs/detect/ folder for the model
```

Need help? Check the full [README.md](README.md)
