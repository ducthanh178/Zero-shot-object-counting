# 🎯 Counting Strategies Guide

Chi tiết về các chiến lược đếm trong Zero-Shot Car Counting

---

## Tổng quan

Hệ thống cung cấp 4 counting strategies khác nhau, mỗi strategy phù hợp với các tình huống khác nhau:

| Strategy | Speed | Accuracy | Best For |
|----------|-------|----------|----------|
| **Density-based** | ⚡⚡⚡ | ⭐⭐ | Ảnh có nhiều xe, mật độ cao |
| **Peak Detection** | ⚡⚡ | ⭐⭐⭐ | Xe cách xa nhau, rõ ràng |
| **Patch-based** | ⚡ | ⭐⭐⭐ | Ảnh lớn, phân bố đều |
| **Adaptive** | ⚡⚡ | ⭐⭐⭐⭐ | Mixed cases, robust |

---

## 1️⃣ Density-Based Counter

### 📝 Mô tả
Đếm dựa trên tổng độ tương đồng (similarity density) trong similarity map.

### 🔧 Hoạt động
1. Normalize similarity map
2. Apply Gaussian smoothing
3. Threshold để tạo binary map
4. Tính tổng density
5. Ước lượng count từ density

### ⚙️ Hyperparameters

```yaml
density:
  threshold: 0.25           # Ngưỡng similarity [0-1]
  normalization: "minmax"   # minmax, zscore, none
  use_gaussian_filter: true # Làm mượt map
  gaussian_sigma: 2.0       # Độ mượt
```

### 💡 Tips
- **Tăng threshold** nếu đếm quá nhiều (false positives)
- **Giảm threshold** nếu đếm quá ít (false negatives)
- **gaussian_sigma lớn hơn** cho ảnh có nhiều noise
- Nhanh nhất, phù hợp cho real-time

### ✅ Ưu điểm
- Rất nhanh
- Đơn giản, ít parameters
- Tốt cho ảnh có mật độ cao

### ❌ Nhược điểm
- Kém chính xác với xe cách xa nhau
- Nhạy cảm với threshold
- Không xử lý tốt occlusion

---

## 2️⃣ Peak Detection Counter

### 📝 Mô tả
Tìm local maxima trong similarity map, mỗi peak = 1 xe.

### 🔧 Hoạt động
1. Smooth similarity map
2. Tìm local maxima
3. Filter theo threshold
4. Đếm số peaks

### ⚙️ Hyperparameters

```yaml
peak_detection:
  min_distance: 10      # Khoảng cách tối thiểu giữa peaks (pixels)
  threshold_abs: 0.3    # Ngưỡng tuyệt đối
  threshold_rel: 0.6    # Ngưỡng tương đối (% của max)
```

### 💡 Tips
- **Tăng min_distance** nếu detect trùng lặp
- **Giảm min_distance** nếu miss xe ở gần nhau
- **threshold_rel** quan trọng hơn threshold_abs
- Tốt nhất cho ảnh có xe rõ ràng, cách xa

### ✅ Ưu điểm
- Chính xác với xe cách xa nhau
- Intuitive (mỗi xe = 1 peak)
- Ít false positives

### ❌ Nhược điểm
- Chậm hơn density
- Khó với xe sát nhau
- Nhạy cảm với min_distance

---

## 3️⃣ Patch-Based Counter

### 📝 Mô tả
Chia ảnh thành patches, đếm patches có xe.

### 🔧 Hoạt động
1. Chia similarity map thành patches
2. Tính score cho mỗi patch
3. Threshold patches
4. Đếm patches có score cao

### ⚙️ Hyperparameters

```yaml
patch_based:
  patch_size: 32        # Kích thước patch (pixels)
  stride: 16            # Stride (overlap nếu < patch_size)
  aggregation: "max"    # max, mean, weighted
```

### 💡 Tips
- **patch_size lớn** cho xe lớn, ảnh resolution cao
- **patch_size nhỏ** cho xe nhỏ, ảnh resolution thấp
- **stride < patch_size** cho overlap, tăng robustness
- **aggregation="max"** thường tốt nhất

### ✅ Ưu điểm
- Tốt cho ảnh lớn
- Xử lý tốt varying sizes
- Parallel-friendly

### ❌ Nhược điểm
- Chậm nhất
- Nhiều hyperparameters
- Có thể over/under count ở boundaries

---

## 4️⃣ Adaptive Counter

### 📝 Mô tả
Tự động điều chỉnh threshold dựa trên đặc điểm ảnh.

### 🔧 Hoạt động
1. Estimate object size từ similarity map
2. Start với initial threshold
3. Iteratively adjust threshold
4. Count connected components
5. Filter theo estimated size

### ⚙️ Hyperparameters

```yaml
adaptive:
  initial_threshold: 0.25    # Threshold khởi đầu
  adjustment_factor: 0.05    # Bước điều chỉnh
  max_iterations: 10         # Số lần điều chỉnh tối đa
```

### 💡 Tips
- Ít cần tune, tự động điều chỉnh
- Tốt nhất cho mixed datasets
- Robust với nhiều conditions
- Slower nhưng more reliable

### ✅ Ưu điểm
- Tự động điều chỉnh
- Robust nhất
- Ít cần manual tuning
- Xử lý tốt varying density

### ❌ Nhược điểm
- Chậm hơn density
- Phức tạp hơn
- Có thể unstable với ảnh weird

---

## 📊 So sánh Performance

### CARPK Dataset (Typical)

| Strategy | MAE | RMSE | Time/Image |
|----------|-----|------|------------|
| Density | 3.5 | 4.8 | 0.05s |
| Peak Detection | 2.8 | 3.9 | 0.12s |
| Patch-based | 3.1 | 4.2 | 0.18s |
| Adaptive | 2.5 | 3.5 | 0.15s |

*(Kết quả example, actual results vary)*

---

## 🎨 Chọn Strategy nào?

### Use Density-based khi:
- ✅ Cần speed (real-time)
- ✅ Ảnh có mật độ cao, đều
- ✅ Có thể trade accuracy cho speed

### Use Peak Detection khi:
- ✅ Xe cách xa nhau rõ ràng
- ✅ Ảnh quality tốt
- ✅ Ít occlusion

### Use Patch-based khi:
- ✅ Ảnh rất lớn (>2000px)
- ✅ Xe có sizes khác nhau nhiều
- ✅ Có GPU mạnh

### Use Adaptive khi:
- ✅ Mixed datasets
- ✅ Không chắc điều kiện ảnh
- ✅ Cần robustness > speed
- ✅ Không muốn tune nhiều

---

## 🔬 Tuning Tips

### General Guidelines

1. **Start với Adaptive**
   - Dễ nhất, ít tune nhất
   - Xem kết quả baseline

2. **Visualize similarity maps**
   - Hiểu pattern của từng strategy
   - Debug issues

3. **Test trên diverse samples**
   - High density vs low density
   - Different weather/lighting
   - Various angles

4. **Iterate**
   - Tune 1 parameter at a time
   - Track metrics carefully

### Parameter Tuning Order

1. **Threshold** (most important)
2. **Smoothing** (gaussian_sigma)
3. **Size parameters** (min_distance, patch_size)
4. **Advanced** (normalization, aggregation)

---

## 💡 Advanced: Ensemble

Bạn có thể combine nhiều strategies:

```python
from src.models.counting_strategies import (
    DensityBasedCounter,
    PeakDetectionCounter,
    AdaptiveCounter
)

# Initialize strategies
density = DensityBasedCounter(config)
peak = PeakDetectionCounter(config)
adaptive = AdaptiveCounter(config)

# Compute counts
count1 = density.count(similarity_map)
count2 = peak.count(similarity_map)
count3 = adaptive.count(similarity_map)

# Ensemble (voting, averaging, etc.)
final_count = int((count1 + count2 + count3) / 3)  # Simple average
# OR
final_count = int(np.median([count1, count2, count3]))  # Median
```

---

## 📚 References

- Similarity Map analysis: CLIP paper
- Peak Detection: SciPy find_peaks
- Connected Components: OpenCV
- Density estimation: Traditional counting methods

---

**Experiment và tìm ra strategy tốt nhất cho use case của bạn! 🚀**


