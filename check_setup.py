"""
Setup validation script
Run this to check if everything is installed correctly
"""

import sys

def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro} (3.8+ required)")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print("\nChecking dependencies...")
    required = {
        'flask': 'Flask',
        'ultralytics': 'Ultralytics YOLOv8',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'yaml': 'PyYAML'
    }

    all_installed = True
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} (not installed)")
            all_installed = False

    return all_installed


def check_directories():
    """Check if required directories exist"""
    print("\nChecking directories...")
    from pathlib import Path

    required_dirs = [
        'dataset',
        'dataset/images',
        'dataset/labels',
        'templates',
        'static'
    ]

    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✓ {dir_path}/")
        else:
            print(f"  ✗ {dir_path}/ (missing)")
            all_exist = False

    return all_exist


def check_files():
    """Check if required files exist"""
    print("\nChecking files...")
    from pathlib import Path

    required_files = {
        'labeling_tool.py': 'Labeling tool',
        'train.py': 'Training script',
        'predict.py': 'Prediction script',
        'requirements.txt': 'Requirements file',
        'templates/labeling.html': 'Labeling template'
    }

    all_exist = True
    for file_path, description in required_files.items():
        path = Path(file_path)
        if path.exists():
            print(f"  ✓ {description}")
        else:
            print(f"  ✗ {description} (missing)")
            all_exist = False

    return all_exist


def check_gpu():
    """Check if GPU is available"""
    print("\nChecking GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✓ GPU available: {gpu_name}")
            print(f"    Training will be fast!")
            return True
        else:
            print(f"  ⚠ No GPU detected")
            print(f"    Training will work but be slower (10-30 min)")
            return True
    except ImportError:
        print(f"  ⚠ PyTorch not installed (optional)")
        print(f"    YOLOv8 will install it automatically when needed")
        return True


def main():
    print("=" * 60)
    print("Object Recognition Trainer - Setup Check")
    print("=" * 60)

    checks = [
        check_python_version(),
        check_dependencies(),
        check_directories(),
        check_files(),
        check_gpu()
    ]

    print("\n" + "=" * 60)
    if all(checks[:4]):  # GPU is optional
        print("✓ All checks passed! You're ready to go!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. python labeling_tool.py  (start labeling)")
        print("2. python train.py          (train your model)")
        print("3. python predict.py --webcam (test it!)")
    else:
        print("✗ Some checks failed")
        print("=" * 60)
        print("\nPlease fix the issues above and try again.")
        print("\nTo install dependencies:")
        print("  pip install -r requirements.txt")


if __name__ == '__main__':
    main()
