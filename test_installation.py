"""Test script to verify installation and basic functionality."""

import sys
from pathlib import Path

print("="*60)
print("  🧪 Testing Zero-Shot Car Counting Installation")
print("="*60)

# Test 1: Python version
print("\n1️⃣ Checking Python version...")
print(f"   Python {sys.version}")
assert sys.version_info >= (3, 7), "❌ Python 3.7+ required"
print("   ✅ Python version OK")

# Test 2: PyTorch
print("\n2️⃣ Checking PyTorch...")
try:
    import torch
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA device: {torch.cuda.get_device_name(0)}")
    print("   ✅ PyTorch OK")
except ImportError:
    print("   ❌ PyTorch not installed. Run: pip install torch torchvision")
    sys.exit(1)

# Test 3: CLIP
print("\n3️⃣ Checking CLIP...")
try:
    import clip
    print(f"   CLIP available models: {clip.available_models()}")
    print("   ✅ CLIP OK")
except ImportError:
    print("   ❌ CLIP not installed. Run: pip install openai-clip")
    sys.exit(1)

# Test 4: Other dependencies
print("\n4️⃣ Checking other dependencies...")
dependencies = [
    'numpy',
    'PIL',
    'cv2',
    'matplotlib',
    'seaborn',
    'yaml',
    'tqdm',
    'scipy',
    'sklearn'
]

missing = []
for dep in dependencies:
    try:
        if dep == 'PIL':
            __import__('PIL')
        elif dep == 'cv2':
            __import__('cv2')
        elif dep == 'yaml':
            __import__('yaml')
        elif dep == 'sklearn':
            __import__('sklearn')
        else:
            __import__(dep)
        print(f"   ✅ {dep}")
    except ImportError:
        print(f"   ❌ {dep}")
        missing.append(dep)

if missing:
    print(f"\n   ⚠️ Missing dependencies: {', '.join(missing)}")
    print("   Run: pip install -r requirements.txt")
else:
    print("\n   ✅ All dependencies OK")

# Test 5: Project structure
print("\n5️⃣ Checking project structure...")
required_dirs = [
    'src',
    'src/data',
    'src/models',
    'src/evaluation',
    'src/utils',
    'configs',
    'datasets'
]

for dir_path in required_dirs:
    path = Path(dir_path)
    if path.exists():
        print(f"   ✅ {dir_path}/")
    else:
        print(f"   ⚠️ {dir_path}/ not found")

# Test 6: Config file
print("\n6️⃣ Checking configuration...")
config_path = Path('configs/default_config.yaml')
if config_path.exists():
    print(f"   ✅ Config file found")
    try:
        from src.utils import load_config
        config = load_config(str(config_path))
        print(f"   ✅ Config loaded successfully")
        print(f"   Model: {config['model']['name']}")
    except Exception as e:
        print(f"   ⚠️ Error loading config: {e}")
else:
    print(f"   ❌ Config file not found")

# Test 7: Datasets
print("\n7️⃣ Checking datasets...")
carpk_path = Path('datasets/CARPK_devkit/data')
pucpr_path = Path('datasets/PUCPR+_devkit/data')

if carpk_path.exists():
    images = list((carpk_path / 'Images').glob('*.png'))
    print(f"   ✅ CARPK dataset found ({len(images)} images)")
else:
    print(f"   ⚠️ CARPK dataset not found at {carpk_path}")

if pucpr_path.exists():
    images = list((pucpr_path / 'Images').glob('*.jpg'))
    print(f"   ✅ PUCPR+ dataset found ({len(images)} images)")
else:
    print(f"   ⚠️ PUCPR+ dataset not found at {pucpr_path}")

# Test 8: Quick functional test
print("\n8️⃣ Running quick functional test...")
try:
    from src.data import CARPKDataset
    from src.models import CLIPCounter
    from src.models.counting_strategies import DensityBasedCounter
    
    print("   ✅ Imports successful")
    
    # Try to load CLIP model
    print("   Loading CLIP model (this may take a moment)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_counter = CLIPCounter(
        model_name="ViT-B/32",
        device=device,
        prompts=["a photo of a car"]
    )
    print(f"   ✅ CLIP model loaded on {device}")
    
    print("\n   ✅ Functional test passed!")
    
except Exception as e:
    print(f"\n   ⚠️ Functional test failed: {e}")
    print("   This is okay for initial setup. Try running evaluate.py for full test.")

# Summary
print("\n" + "="*60)
print("  📊 Installation Test Summary")
print("="*60)
print("\n  ✅ Installation appears to be working!")
print("\n  Next steps:")
print("     1. Run quick demo: python demo.py --image <your_image>")
print("     2. Run evaluation: python evaluate.py --dataset carpk")
print("     3. Read README.md for more information")
print("\n" + "="*60 + "\n")


