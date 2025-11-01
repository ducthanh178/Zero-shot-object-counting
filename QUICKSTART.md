# 🚀 Quick Start Guide

Hướng dẫn bắt đầu nhanh với Zero-Shot Car Counting

---

## ⚡ Cài đặt nhanh (5 phút)

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Test installation

```bash
python -c "import torch; import clip; print('✓ Installation successful!')"
```

---

## 🎯 Demo đầu tiên (2 phút)

### Chạy demo trên một ảnh mẫu:

```bash
# Windows
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output demo_result.png --show

# Linux/Mac
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00001.png --output demo_result.png --show
```

Kết quả sẽ hiển thị:
- Số xe được đếm
- Similarity heatmap
- Visualization được lưu vào `demo_result.png`

---

## 📊 Evaluation nhanh

### Test trên 10 ảnh đầu tiên của CARPK:

Tạo file `quick_test.py`:

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.utils import load_config, get_device
from src.data import CARPKDataset
from src.models import CLIPCounter
from src.models.counting_strategies import DensityBasedCounter
from src.evaluation import compute_mae, compute_rmse

# Load config
config = load_config('configs/default_config.yaml')

# Load dataset (first 10 images)
dataset = CARPKDataset(config['data']['carpk']['root'], split='test')

# Initialize model
device = get_device(config)
clip_counter = CLIPCounter(
    model_name=config['model']['name'],
    device=str(device),
    prompts=["a photo of a car"]
)

# Initialize counter
counter = DensityBasedCounter(config['counting']['density'])

# Evaluate
predictions = []
ground_truths = []

print("Testing on first 10 images...")
for i in range(min(10, len(dataset))):
    data = dataset[i]
    image = data['image']
    gt_count = data['count']
    
    sim_map = clip_counter.compute_similarity_map(image)
    pred_count = counter.count(sim_map)
    
    predictions.append(pred_count)
    ground_truths.append(gt_count)
    
    print(f"Image {i+1}: Predicted={pred_count}, Actual={gt_count}, Error={abs(pred_count-gt_count)}")

# Compute metrics
mae = compute_mae(predictions, ground_truths)
rmse = compute_rmse(predictions, ground_truths)

print(f"\n✅ Quick Test Results:")
print(f"   MAE:  {mae:.2f}")
print(f"   RMSE: {rmse:.2f}")
```

Chạy:

```bash
python quick_test.py
```

---

## 🎨 Các ví dụ sử dụng

### 1. Thử các strategies khác nhau

```bash
# Density-based (nhanh nhất)
python demo.py --image your_image.png --strategy density --output result_density.png

# Peak detection (chính xác hơn)
python demo.py --image your_image.png --strategy peak_detection --output result_peak.png

# Adaptive (robust nhất)
python demo.py --image your_image.png --strategy adaptive --output result_adaptive.png
```

### 2. Thử các text prompts khác nhau

```bash
# Prompt cơ bản
python demo.py --image your_image.png --prompt "a photo of a car"

# Prompt cụ thể hơn
python demo.py --image your_image.png --prompt "an aerial view of cars in a parking lot"

# Prompt đơn giản
python demo.py --image your_image.png --prompt "car"
```

### 3. Batch evaluation

```bash
# Evaluate toàn bộ CARPK test set
python evaluate.py --dataset carpk --split test --visualize

# Evaluate PUCPR+ với phân tích weather
python evaluate.py --dataset pucpr --split test --visualize

# Evaluate cả hai
python evaluate.py --dataset both --split test --visualize --save_predictions
```

---

## 🔧 Troubleshooting

### ❌ Lỗi: "CUDA out of memory"

**Giải pháp:**
```yaml
# Trong configs/default_config.yaml, thay đổi:
model:
  device: "cpu"  # Sử dụng CPU thay vì GPU
```

Hoặc giảm kích thước ảnh:
```yaml
preprocessing:
  max_size: 512  # Giảm từ 1024 xuống 512
```

### ❌ Lỗi: "No module named 'clip'"

**Giải pháp:**
```bash
pip install openai-clip
```

### ❌ Kết quả đếm không chính xác

**Giải pháp:** Thử điều chỉnh threshold trong config:

```yaml
counting:
  density:
    threshold: 0.3  # Tăng nếu đếm quá nhiều, giảm nếu đếm quá ít
```

---

## 📚 Tiếp theo?

1. ✅ Đọc [README.md](README.md) để hiểu chi tiết hơn
2. ✅ Xem [configs/default_config.yaml](configs/default_config.yaml) để tune parameters
3. ✅ Chạy full evaluation: `python evaluate.py --dataset both --visualize`
4. ✅ Thử nghiệm với ảnh của riêng bạn

---

## 💡 Tips

- **Ảnh đẹp hơn = kết quả tốt hơn**: Ảnh rõ nét, góc chụp từ trên cao
- **Text prompt quan trọng**: Thử nhiều prompts khác nhau
- **Strategy phụ thuộc dataset**: 
  - Density tốt cho ảnh có nhiều xe
  - Peak detection tốt cho ảnh có ít xe, cách xa nhau
  - Adaptive tốt cho mixed cases
- **GPU tốt hơn CPU**: Nhanh hơn 10-50x

---

**Chúc bạn may mắn! 🎉**


