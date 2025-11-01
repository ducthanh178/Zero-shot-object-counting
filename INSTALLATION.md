# 💻 Hướng dẫn Cài đặt Chi tiết

---

## 🖥️ Yêu cầu hệ thống

### **Tối thiểu:**
- Python 3.7+
- RAM: 4GB
- Disk: 5GB (cho datasets)
- OS: Windows 10/11, Ubuntu 18.04+, macOS 10.14+

### **Khuyến nghị:**
- Python 3.8+
- RAM: 8GB+
- GPU: NVIDIA GPU với 4GB+ VRAM
- CUDA 11.0+ (nếu dùng GPU)

---

## 📦 Cài đặt từng bước

### **Bước 1: Kiểm tra Python**

```bash
python --version
# hoặc
python3 --version
```

Nếu chưa có Python, tải tại: https://www.python.org/downloads/

### **Bước 2: Clone/Download Project**

```bash
# Nếu dùng Git
git clone <repository_url>
cd project_computer_vision

# Hoặc download ZIP và extract
```

### **Bước 3: Tạo Virtual Environment**

#### Windows:
```cmd
python -m venv venv
venv\Scripts\activate
```

#### Linux/Mac:
```bash
python3 -m venv venv
source venv/bin/activate
```

Bạn sẽ thấy `(venv)` ở đầu dòng lệnh.

### **Bước 4: Upgrade pip**

```bash
python -m pip install --upgrade pip
```

### **Bước 5: Cài đặt PyTorch**

#### Với GPU (CUDA):
```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### Chỉ CPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### **Bước 6: Cài đặt Dependencies**

```bash
pip install -r requirements.txt
```

Quá trình này có thể mất 5-10 phút.

### **Bước 7: Verify Installation**

```bash
python test_installation.py
```

Bạn sẽ thấy:
```
✅ Python version OK
✅ PyTorch OK
✅ CLIP OK
✅ All dependencies OK
...
✅ Installation appears to be working!
```

---

## 🐛 Troubleshooting

### **Lỗi 1: "No module named 'clip'"**

**Giải pháp:**
```bash
pip install openai-clip
```

### **Lỗi 2: "CUDA out of memory"**

**Giải pháp 1:** Sử dụng CPU
```yaml
# Trong configs/default_config.yaml
model:
  device: "cpu"
```

**Giải pháp 2:** Giảm batch size hoặc image size
```yaml
preprocessing:
  max_size: 512  # Giảm từ 1024
```

### **Lỗi 3: "ModuleNotFoundError: No module named 'src'"**

**Giải pháp:**
```bash
# Đảm bảo bạn đang ở thư mục gốc của project
cd project_computer_vision
python demo.py ...
```

### **Lỗi 4: "FileNotFoundError: [Errno 2] No such file or directory: 'datasets/...'"**

**Giải pháp:**
Kiểm tra datasets đã được copy đúng vị trí:
```
project_computer_vision/
└── datasets/
    ├── CARPK_devkit/
    └── PUCPR+_devkit/
```

### **Lỗi 5: "Permission denied" (Linux/Mac)**

**Giải pháp:**
```bash
chmod +x demo.py evaluate.py
# Hoặc chạy với python
python demo.py ...
```

### **Lỗi 6: PyTorch version mismatch**

**Giải pháp:**
```bash
pip uninstall torch torchvision
# Sau đó cài lại theo hướng dẫn Bước 5
```

---

## 🔍 Kiểm tra Chi tiết

### **1. Kiểm tra PyTorch**

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### **2. Kiểm tra CLIP**

```python
import clip
print(f"Available CLIP models: {clip.available_models()}")
model, preprocess = clip.load("ViT-B/32")
print("✅ CLIP loaded successfully")
```

### **3. Kiểm tra Datasets**

```python
from pathlib import Path

carpk_path = Path("datasets/CARPK_devkit/data")
pucpr_path = Path("datasets/PUCPR+_devkit/data")

print(f"CARPK exists: {carpk_path.exists()}")
print(f"PUCPR+ exists: {pucpr_path.exists()}")

if carpk_path.exists():
    images = list((carpk_path / "Images").glob("*.png"))
    print(f"CARPK images: {len(images)}")

if pucpr_path.exists():
    images = list((pucpr_path / "Images").glob("*.jpg"))
    print(f"PUCPR+ images: {len(images)}")
```

---

## 🚀 Quick Start sau khi Cài đặt

### **Test 1: Quick Example**

```bash
python example_quick_test.py
```

### **Test 2: Demo**

```bash
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --show
```

### **Test 3: Small Evaluation**

Tạo file `test_eval.py`:
```python
import sys
sys.path.append('.')

from src.utils import load_config, get_device
from src.data import CARPKDataset
from src.models import CLIPCounter
from src.models.counting_strategies import DensityBasedCounter
from src.evaluation import compute_mae, compute_rmse

config = load_config('configs/default_config.yaml')
dataset = CARPKDataset(config['data']['carpk']['root'], split='test')

# Test on first 3 images
clip_counter = CLIPCounter(model_name="ViT-B/32", device="cpu", prompts=["a photo of a car"])
counter = DensityBasedCounter(config['counting']['density'])

preds, gts = [], []
for i in range(3):
    data = dataset[i]
    sim_map = clip_counter.compute_similarity_map(data['image'])
    pred = counter.count(sim_map)
    preds.append(pred)
    gts.append(data['count'])
    print(f"Image {i+1}: Pred={pred}, GT={data['count']}")

print(f"\nMAE: {compute_mae(preds, gts):.2f}")
```

Chạy:
```bash
python test_eval.py
```

---

## 📊 Performance Tips

### **1. Tăng tốc với GPU**

Đảm bảo sử dụng GPU:
```yaml
# configs/default_config.yaml
model:
  device: "cuda"  # Thay vì "cpu"
```

### **2. Giảm thời gian load CLIP**

Chỉ load model một lần và reuse:
```python
# Tốt ✅
clip_counter = CLIPCounter()
for image in images:
    clip_counter.compute_similarity_map(image)

# Tệ ❌
for image in images:
    clip_counter = CLIPCounter()  # Load lại mỗi lần!
    clip_counter.compute_similarity_map(image)
```

### **3. Batch Processing**

```python
# Xử lý nhiều ảnh cùng lúc (nếu có GPU đủ mạnh)
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, batch_size=4, num_workers=2)
```

---

## 🔧 Cấu hình cho Máy yếu

Nếu máy của bạn yếu (RAM < 8GB, không có GPU):

### **configs/low_resource_config.yaml**

```yaml
model:
  name: "ViT-B/32"  # Nhẹ nhất
  device: "cpu"

preprocessing:
  max_size: 512  # Giảm resolution

counting:
  strategy: "density"  # Nhanh nhất

evaluation:
  batch_size: 1
  save_visualizations: false  # Tiết kiệm disk
```

Chạy với config này:
```bash
python evaluate.py --config configs/low_resource_config.yaml --dataset carpk
```

---

## 📝 Checklist Cài đặt

- [ ] Python 3.7+ installed
- [ ] Virtual environment created và activated
- [ ] PyTorch installed (với hoặc không GPU)
- [ ] `pip install -r requirements.txt` thành công
- [ ] `python test_installation.py` pass tất cả tests
- [ ] Datasets ở đúng vị trí
- [ ] `python demo.py` chạy được
- [ ] `python example_quick_test.py` cho kết quả

Nếu tất cả đều ✅, bạn đã sẵn sàng! 🎉

---

## 🆘 Cần trợ giúp?

1. **Check lại từng bước** trong guide này
2. **Run test_installation.py** để xem lỗi cụ thể
3. **Google error message** đầy đủ
4. **Check PyTorch installation**: https://pytorch.org/get-started/locally/
5. **Tạo Issue** với error logs đầy đủ

---

**Chúc bạn cài đặt thành công! 🚀**


