# 🚀 Bắt Đầu Ngay - 3 Bước Đơn Giản

---

## ⚡ TL;DR - Chạy ngay trong 5 phút!

```bash
# Bước 1: Cài đặt
pip install -r requirements.txt

# Bước 2: Test installation
python test_installation.py

# Bước 3: Chạy demo
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --output result.png --show
```

**Xong! 🎉** Bạn vừa đếm xe bằng zero-shot learning!

---

## 📚 Hướng dẫn Chi tiết theo Mục đích

### 🎯 Mục đích 1: **Tôi muốn test nhanh xem hệ thống hoạt động**

```bash
# 1. Cài đặt (một lần duy nhất)
pip install torch torchvision openai-clip numpy pillow opencv-python matplotlib seaborn tqdm pyyaml scipy scikit-learn

# 2. Test
python example_quick_test.py
```

**Kết quả:** Bạn sẽ thấy kết quả đếm trên 5 ảnh mẫu trong vài phút.

---

### 🔬 Mục đích 2: **Tôi muốn evaluate toàn bộ dataset**

```bash
# Evaluate trên CARPK test set (460 ảnh)
python evaluate.py --dataset carpk --split test --strategy density --visualize --save_predictions

# Xem kết quả
# results/
#   ├── evaluation_summary.json       ← Metrics tổng hợp
#   ├── predictions/carpk_predictions.json  ← Chi tiết predictions
#   └── visualizations/carpk/         ← Plots và heatmaps
```

**Thời gian:** ~5-10 phút với GPU, ~30-60 phút với CPU.

---

### 🎨 Mục đích 3: **Tôi muốn thử trên ảnh của mình**

```bash
# Đếm xe trên ảnh của bạn
python demo.py \
    --image path/to/your/image.jpg \
    --strategy adaptive \
    --prompt "a photo of a car" \
    --output my_result.png \
    --show
```

**Tips:**
- Ảnh tốt nhất: Góc chụp từ trên cao, xe rõ ràng
- Thử các strategies khác: `density`, `peak_detection`, `adaptive`
- Thử prompts khác: `"car"`, `"vehicle"`, `"automobile"`

---

### 📊 Mục đích 4: **Tôi muốn so sánh các strategies**

```bash
# Chạy evaluate với từng strategy
python evaluate.py --dataset carpk --strategy density
python evaluate.py --dataset carpk --strategy peak_detection
python evaluate.py --dataset carpk --strategy adaptive

# So sánh kết quả trong results/evaluation_summary.json
```

---

### 🌦️ Mục đích 5: **Tôi muốn phân tích weather robustness**

```bash
# Evaluate PUCPR+ (tự động phân tích theo weather)
python evaluate.py --dataset pucpr --split test --visualize

# Xem weather comparison chart:
# results/visualizations/pucpr/weather_comparison.png
```

---

### 🧪 Mục đích 6: **Tôi muốn tune hyperparameters**

1. Copy config:
```bash
cp configs/default_config.yaml configs/my_config.yaml
```

2. Edit `configs/my_config.yaml`:
```yaml
counting:
  density:
    threshold: 0.30  # Thay đổi từ 0.25
    gaussian_sigma: 3.0  # Thay đổi từ 2.0
```

3. Chạy với config mới:
```bash
python evaluate.py --config configs/my_config.yaml --dataset carpk
```

---

### 💻 Mục đích 7: **Tôi muốn integrate vào code của mình**

```python
# your_script.py
import sys
sys.path.append('path/to/project_computer_vision')

from src.models import CLIPCounter
from src.models.counting_strategies import DensityBasedCounter
from src.utils import load_config
from PIL import Image

# Initialize (once)
config = load_config('configs/default_config.yaml')
clip_counter = CLIPCounter(
    model_name="ViT-B/32",
    device="cuda",  # or "cpu"
    prompts=["a photo of a car"]
)
counter = DensityBasedCounter(config['counting']['density'])

# Use (many times)
def count_cars(image_path):
    image = Image.open(image_path).convert('RGB')
    similarity_map = clip_counter.compute_similarity_map(image)
    count = counter.count(similarity_map)
    return count

# Example
count = count_cars("my_image.jpg")
print(f"Found {count} cars")
```

---

## 🎯 Workflows Thông dụng

### **Workflow 1: Quick Research**

```bash
# 1. Test installation
python test_installation.py

# 2. Explore data
python example_quick_test.py

# 3. Run evaluation
python evaluate.py --dataset both --visualize

# 4. Analyze results
cat results/evaluation_summary.json
```

### **Workflow 2: Paper Experiments**

```bash
# Baseline
python evaluate.py --dataset carpk --strategy density --save_predictions

# Improved
python evaluate.py --dataset carpk --strategy adaptive --save_predictions

# Weather analysis
python evaluate.py --dataset pucpr --visualize

# Generate all visualizations
python evaluate.py --dataset both --visualize --num_samples 50
```

### **Workflow 3: Production Deployment**

```python
# production_counter.py
from src.models import CLIPCounter
from src.models.counting_strategies import AdaptiveCounter
from src.utils import load_config
import torch

class ProductionCarCounter:
    def __init__(self):
        self.config = load_config('configs/default_config.yaml')
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.clip_counter = CLIPCounter(
            model_name="ViT-B/32",
            device=self.device,
            prompts=["a photo of a car"]
        )
        
        self.counter = AdaptiveCounter(self.config['counting']['adaptive'])
    
    def count(self, image):
        """Count cars in image."""
        sim_map = self.clip_counter.compute_similarity_map(image)
        return self.counter.count(sim_map)

# Usage
counter = ProductionCarCounter()
count = counter.count(image)
```

---

## 📖 Tài liệu Tham khảo

| Document | Purpose | When to Read |
|----------|---------|--------------|
| **README.md** | Comprehensive guide | Đầu tiên |
| **QUICKSTART.md** | Quick setup | Khi bắt đầu |
| **INSTALLATION.md** | Detailed installation | Khi gặp lỗi cài đặt |
| **STRATEGIES.md** | Strategy details | Khi tune parameters |
| **PROJECT_SUMMARY.md** | Project overview | Để hiểu tổng quan |
| **FILES_CREATED.md** | File listing | Reference |

---

## 🆘 Troubleshooting Quick Guide

### ❌ "CUDA out of memory"
```yaml
# config: device: "cpu"
python evaluate.py --config configs/default_config.yaml
```

### ❌ "No module named 'clip'"
```bash
pip install openai-clip
```

### ❌ Kết quả không chính xác
```yaml
# Tune threshold trong config
counting:
  density:
    threshold: 0.3  # Tăng nếu đếm quá nhiều, giảm nếu đếm quá ít
```

### ❌ Chạy quá chậm
- Sử dụng GPU: `device: "cuda"`
- Giảm image size: `max_size: 512`
- Dùng strategy nhanh: `strategy: "density"`

---

## ✅ Checklist Bắt đầu

- [ ] Python 3.7+ installed
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Test passed: `python test_installation.py`
- [ ] Demo worked: `python demo.py --image <image> --show`
- [ ] Read README.md
- [ ] Know where to find help: Các .md files

---

## 🎓 Learning Path

### **Day 1: Setup & Basics**
1. Install dependencies
2. Run `test_installation.py`
3. Try `demo.py` on sample images
4. Read `QUICKSTART.md`

### **Day 2: Understand System**
1. Read `README.md` thoroughly
2. Explore datasets with `example_quick_test.py`
3. Try different strategies
4. Read `STRATEGIES.md`

### **Day 3: Experimentation**
1. Run full evaluation on CARPK
2. Analyze weather effects on PUCPR+
3. Tune hyperparameters
4. Compare strategies

### **Day 4: Advanced**
1. Integrate into your code
2. Try ensemble methods
3. Custom prompts
4. Production deployment

---

## 💡 Pro Tips

1. **Start Small**: Test trên vài ảnh trước khi chạy full evaluation
2. **Use GPU**: Nhanh hơn CPU 10-50x
3. **Visualize Always**: Giúp hiểu model behavior
4. **Tune Iteratively**: Thay đổi 1 parameter mỗi lần
5. **Save Results**: Luôn dùng `--save_predictions`
6. **Document Experiments**: Ghi lại config và kết quả

---

## 🚀 Ready? Let's Go!

**Bắt đầu với:**

```bash
# Windows
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --show

# Linux/Mac
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --show
```

**Chúc bạn thành công! 🎉**

---

**Need Help?** Check:
- 📖 README.md
- ⚡ QUICKSTART.md
- 🔧 INSTALLATION.md
- 🎯 STRATEGIES.md


