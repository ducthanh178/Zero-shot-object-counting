# ⚡ COMMANDS REFERENCE - Copy & Paste Nhanh

Tổng hợp tất cả câu lệnh quan trọng - chỉ cần copy và chạy!

---

## 🔧 SETUP (Chỉ chạy 1 lần)

### Windows:
```cmd
cd C:\Users\ASUS\Desktop\CAO_HOC\HK1 UIT\vision_computer\project_computer_vision
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python test_installation.py
```

### Mac/Linux:
```bash
cd ~/path/to/project_computer_vision
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python test_installation.py
```

---

## 🎨 DEMO - Test Nhanh

### Demo cơ bản (Windows):
```cmd
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output demo_result.png --show
```

### Demo cơ bản (Mac/Linux):
```bash
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --output demo_result.png --show
```

### Thử strategies khác:
```bash
# Density (fast)
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --strategy density --output result_density.png

# Peak Detection (accurate)
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --strategy peak_detection --output result_peak.png

# Adaptive (robust)
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --strategy adaptive --output result_adaptive.png
```

### Thử prompts khác:
```bash
python demo.py --image your_image.jpg --prompt "car" --output result.png
python demo.py --image your_image.jpg --prompt "vehicle in parking lot" --output result.png
python demo.py --image your_image.jpg --prompt "automobile" --output result.png
```

---

## 🧪 QUICK TEST

### Test trên 5 ảnh:
```bash
python example_quick_test.py
```

---

## 🔬 EVALUATION

### CARPK dataset (460 test images):

#### Evaluation cơ bản:
```bash
python evaluate.py --dataset carpk --split test
```

#### Với visualizations:
```bash
python evaluate.py --dataset carpk --split test --visualize --num_samples 10
```

#### Với visualizations + save predictions:
```bash
python evaluate.py --dataset carpk --split test --visualize --num_samples 10 --save_predictions
```

### PUCPR+ dataset (25 test images):

#### Cơ bản:
```bash
python evaluate.py --dataset pucpr --split test
```

#### Với weather analysis:
```bash
python evaluate.py --dataset pucpr --split test --visualize --save_predictions
```

### Cả hai datasets:
```bash
python evaluate.py --dataset both --split test --visualize --save_predictions
```

---

## 🎯 STRATEGIES COMPARISON

### Chạy với từng strategy:
```bash
# Density-based (fastest)
python evaluate.py --dataset carpk --strategy density --visualize --save_predictions

# Peak Detection (most accurate)
python evaluate.py --dataset carpk --strategy peak_detection --visualize --save_predictions

# Patch-based
python evaluate.py --dataset carpk --strategy patch_based --visualize --save_predictions

# Adaptive (most robust)
python evaluate.py --dataset carpk --strategy adaptive --visualize --save_predictions
```

---

## 📊 XEM KẾT QUẢ

### Xem JSON results:

#### Windows:
```cmd
notepad results\evaluation_summary.json
notepad results\predictions\carpk_predictions.json
notepad results\predictions\pucpr_predictions.json
```

#### Mac/Linux:
```bash
cat results/evaluation_summary.json
cat results/predictions/carpk_predictions.json | jq .
cat results/predictions/pucpr_predictions.json | jq .
```

### Mở visualizations:

#### Windows:
```cmd
explorer results\visualizations
start results\visualizations\carpk\predictions_vs_gt.png
start results\visualizations\carpk\error_distribution.png
```

#### Mac:
```bash
open results/visualizations
open results/visualizations/carpk/predictions_vs_gt.png
```

#### Linux:
```bash
xdg-open results/visualizations
```

---

## 🔧 CUSTOM CONFIG

### Tạo custom config:
```bash
cp configs/default_config.yaml configs/my_config.yaml
```

### Chạy với custom config:
```bash
python evaluate.py --config configs/my_config.yaml --dataset carpk
```

---

## 🌦️ WEATHER ANALYSIS (PUCPR+)

### Evaluate by weather:
```bash
# All weather conditions (automatic)
python evaluate.py --dataset pucpr --visualize

# Results will include:
# - Overall metrics
# - Per-weather metrics (Sunny, Rainy, Cloudy)
# - Weather comparison chart
```

---

## 💻 SỬ DỤNG CHỈ CPU (Nếu không có GPU)

### Edit config:
```bash
# Open configs/default_config.yaml
# Change: device: "cpu"
```

### Hoặc override trong code:
```python
# Trong src/models/clip_counter.py
device = "cpu"  # Force CPU
```

---

## 🚀 QUICK COMMANDS FOR PAPER

### Full pipeline cho báo cáo:
```bash
# 1. Test installation
python test_installation.py

# 2. Quick demo
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output fig1_demo.png

# 3. Evaluate CARPK with all strategies
python evaluate.py --dataset carpk --strategy density --visualize --save_predictions
python evaluate.py --dataset carpk --strategy peak_detection --visualize --save_predictions
python evaluate.py --dataset carpk --strategy adaptive --visualize --save_predictions

# 4. Evaluate PUCPR+ (weather analysis)
python evaluate.py --dataset pucpr --visualize --save_predictions

# 5. Full evaluation
python evaluate.py --dataset both --visualize --num_samples 20 --save_predictions
```

---

## 📦 BATCH PROCESSING

### Process nhiều ảnh tùy chỉnh:
```python
# create_batch_demo.py
import sys
from pathlib import Path
sys.path.append('.')

from src.models import CLIPCounter
from src.models.counting_strategies import DensityBasedCounter
from src.utils import load_config
from PIL import Image

config = load_config('configs/default_config.yaml')
clip_counter = CLIPCounter(model_name="ViT-B/32", device="cuda", prompts=["a photo of a car"])
counter = DensityBasedCounter(config['counting']['density'])

image_paths = [
    "path/to/image1.jpg",
    "path/to/image2.jpg",
    "path/to/image3.jpg",
]

for img_path in image_paths:
    image = Image.open(img_path).convert('RGB')
    sim_map = clip_counter.compute_similarity_map(image)
    count = counter.count(sim_map)
    print(f"{img_path}: {count} cars")
```

### Chạy:
```bash
python create_batch_demo.py
```

---

## 🔍 DEBUG & VERBOSE

### Chạy với verbose output:
```bash
python evaluate.py --dataset carpk --visualize --save_predictions 2>&1 | tee output.log
```

### Check GPU usage:
```bash
# Windows
nvidia-smi

# Linux
watch -n 1 nvidia-smi
```

---

## 🧹 CLEANUP

### Xóa results cũ:
```bash
# Windows
rmdir /s /q results
mkdir results\visualizations results\predictions

# Mac/Linux
rm -rf results
mkdir -p results/visualizations results/predictions
```

### Deactivate virtual environment:
```bash
deactivate
```

---

## 📝 EXPORT RESULTS

### Export metrics to CSV:
```python
# export_metrics.py
import json
import csv

with open('results/evaluation_summary.json') as f:
    data = json.load(f)

with open('results_summary.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Dataset', 'MAE', 'RMSE', 'Accuracy@3'])
    for dataset, metrics in data['results'].items():
        writer.writerow([
            dataset,
            metrics['mae'],
            metrics['rmse'],
            metrics['accuracy_within_3']
        ])
```

---

## 🎓 COMMON WORKFLOWS

### Workflow 1: Quick Demo cho Presentation
```bash
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output demo.png --show
python demo.py --image datasets\PUCPR+_devkit\data\Images\0_Sunny.jpg --output demo_sunny.png
python demo.py --image datasets\PUCPR+_devkit\data\Images\0_Rainy.jpg --output demo_rainy.png
```

### Workflow 2: Full Evaluation cho Paper
```bash
python evaluate.py --dataset both --strategy adaptive --visualize --num_samples 50 --save_predictions
```

### Workflow 3: Strategy Comparison
```bash
for strategy in density peak_detection patch_based adaptive; do
    python evaluate.py --dataset carpk --strategy $strategy --save_predictions
done
```

### Workflow 4: Hyperparameter Tuning
```bash
# Edit configs/default_config.yaml: threshold = 0.20
python evaluate.py --dataset carpk --save_predictions
# Edit configs/default_config.yaml: threshold = 0.25
python evaluate.py --dataset carpk --save_predictions
# Edit configs/default_config.yaml: threshold = 0.30
python evaluate.py --dataset carpk --save_predictions
```

---

## 🆘 EMERGENCY COMMANDS

### Khi pip install bị lỗi:
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --no-cache-dir
```

### Khi import bị lỗi:
```bash
pip uninstall openai-clip open-clip-torch
pip install openai-clip
```

### Khi CUDA bị lỗi:
```bash
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## 📋 COPY-PASTE TEMPLATE

### For Windows (Full Setup + Eval):
```cmd
cd C:\Users\ASUS\Desktop\CAO_HOC\HK1 UIT\vision_computer\project_computer_vision
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python test_installation.py
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output demo.png --show
python evaluate.py --dataset both --visualize --save_predictions
```

### For Mac/Linux (Full Setup + Eval):
```bash
cd ~/path/to/project_computer_vision
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python test_installation.py
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --output demo.png --show
python evaluate.py --dataset both --visualize --save_predictions
```

---

**💡 TIP: Bookmark file này để tham khảo nhanh!**

**🔖 Quick Links:**
- Hướng dẫn chi tiết: `HUONG_DAN_CHAY.md`
- Checklist: `CHECKLIST.md`
- Full docs: `README.md`

