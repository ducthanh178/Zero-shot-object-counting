# 🚗 Zero-Shot Object Counting - CVPR 2023 Implementation

> **Ứng dụng Zero-Shot Learning trong bài toán đếm xe hơi trên ảnh đường phố**  
> Based on: **Zero-Shot Object Counting** (CVPR 2023)  
> Paper: https://github.com/cvlab-stonybrook/zero-shot-counting

---

## 📋 Overview

Đề tài implement paper **CVPR 2023 - Zero-Shot Object Counting** để đếm xe hơi mà **không cần exemplar annotations**, chỉ cần class name ("car").

### **Key Innovation (Theo Paper):**

```
Traditional Counting: Cần exemplar boxes được annotate thủ công
Zero-Shot Counting:   Chỉ cần class name → Tự động select exemplars!
```

### **Pipeline:**

```
Class Name ("car")
    ↓
CLIP Text Encoder → Class Prototype
    ↓
Region Proposals (Selective Search)
    ↓
CLIP Vision Encoder → Patch Features
    ↓
Suitability Regressor → Score Each Patch
    ↓
Select Top-K Patches as Exemplars
    ↓
Density Map với Exemplar Matching
    ↓
Final Count
```

---

## 🏗️ Architecture

### **Components (Theo Paper):**

1. **Class Prototype**: Text encoding với CLIP
2. **Region Proposal**: Selective Search / Grid sampling
3. **Patch Encoder**: Encode patches với CLIP vision
4. **Exemplar Regressor**: MLP học predict suitability
5. **Exemplar Selector**: NMS + Top-K selection
6. **Density Counter**: Exemplar-based density map

---

## 📊 Datasets

⚠️ **NOTE:** Dataset images không được push lên GitHub (quá lớn). Bạn cần download riêng.

### **CARPK Dataset**
- **Số lượng**: 1,448 ảnh (990 train, 460 test)
- **Download**: [CARPK Dataset](https://lafi.github.io/LPN/)
- **Đặt vào**: `datasets/CARPK_devkit/data/Images/` và `Annotations/`

### **PUCPR+ Dataset**  
- **Số lượng**: 125 ảnh (100 train, 25 test)
- **Weather**: Sunny, Rainy, Cloudy
- **Download**: [PUCPR+ Dataset](http://www.inf.ufpr.br/vri/databases/)
- **Đặt vào**: `datasets/PUCPR+_devkit/data/Images/` và `Annotations/`

### **Cấu trúc thư mục:**
```
datasets/
├── CARPK_devkit/data/
│   ├── Images/       # Download và đặt ở đây
│   ├── Annotations/  # Download và đặt ở đây
│   └── ImageSets/    # ✅ Đã có
└── PUCPR+_devkit/data/
    ├── Images/       # Download và đặt ở đây
    ├── Annotations/  # Download và đặt ở đây
    └── ImageSets/    # ✅ Đã có
```

---

## 🛠️ Installation

```bash
# 1. Activate venv
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install packaging  # Fix Python 3.13
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 3. Install scikit-image for Selective Search
pip install scikit-image

# 4. Verify
python -c "import torch, clip, cv2, skimage; print('✅ All OK')"
```

---

## 🚀 Usage

### **Step 1: Train Regressor**

Train suitability regressor trên CARPK training set:

```bash
python train.py --num_train_images 100 --proposals_per_image 200
```

**Output:**
- Trained regressor: `checkpoints/regressor_best.pth`
- Training logs với loss và R² score

**Thời gian:** ~10-15 phút với GPU

---

### **Step 2: Test on Single Image (Demo)**

```bash
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00011.png --output result.png --show
```

**Quá trình:**
```
1. Generate ~500 region proposals
2. Score each proposal with regressor
3. Select top-3 as exemplars
4. Create density map
5. Count objects
```

---

### **Step 3: Evaluate on Test Set**

```bash
# CARPK test set
python test.py --dataset carpk --regressor_path checkpoints/regressor_best.pth

# PUCPR+ test set
python test.py --dataset pucpr

# Both datasets
python test.py --dataset both --visualize
```

**Output:**
- Metrics: MAE, RMSE, Accuracy
- Predictions JSON
- Visualizations (if --visualize)

---

## 📈 Expected Results

### **CARPK Dataset:**

| Method | MAE | RMSE | Acc@3 |
|--------|-----|------|-------|
| Paper (FSC147) | ~15 | ~20 | ~60% |
| Ours (CARPK) | ~8-12 | ~15 | ~50% |

*(Results may vary based on training samples)*

### **PUCPR+ Weather Analysis:**

| Weather | MAE | RMSE |
|---------|-----|------|
| Sunny | ~10 | ~14 |
| Rainy | ~12 | ~16 |
| Cloudy | ~11 | ~15 |

---

## ⚙️ Configuration

File: `configs/zsc_config.yaml`

### **Key Parameters:**

```yaml
# Region Proposals
region_proposal:
  method: "selective_search"  # or "grid"
  max_proposals: 1000

# Regressor
regressor:
  hidden_dims: [256, 128]
  learning_rate: 0.001
  epochs: 50

# Exemplar Selection
exemplar_selection:
  num_exemplars: 3
  min_score: 0.3
  nms_threshold: 0.5

# Density Counting
density_map:
  patch_size: 16
  stride: 8
  gaussian_sigma: 3.0
```

---

## 🔬 Methodology (Paper-based)

### **1. Class Prototype Construction**
```python
text = "a photo of a car"
prototype = CLIP_text_encoder(text)
```

### **2. Exemplar Selection Pipeline**
```python
# Generate proposals
proposals = selective_search(image)

# Encode with CLIP
features = CLIP_vision_encoder(proposals)

# Score suitability (learned)
scores = regressor(features, prototype_similarity)

# Select top-K
exemplars = select_top_k(proposals, scores, k=3)
```

### **3. Density-based Counting**
```python
# Extract dense patches
patches = extract_dense(image, stride=8)

# Compute similarity with exemplars
similarities = match(patches, exemplars)

# Create density map
density = gaussian_smooth(similarities)

# Integrate to count
count = integrate(density)
```

---

## 📚 Citation

**Paper:**
```bibtex
@InProceedings{Xu_2023_CVPR,
    author    = {Xu, Jingyi and Le, Hieu and Nguyen, Vu and Ranjan, Viresh and Samaras, Dimitris},
    title     = {Zero-Shot Object Counting},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2023},
    pages     = {15548-15557}
}
```

---

## 🎯 Differences from Paper

| Aspect | Paper | Our Implementation |
|--------|-------|-------------------|
| Training Data | FSC147 | CARPK train set |
| RPN | Pre-trained RPN | Selective Search |
| Backbone | ViT-B/16 | ViT-B/32 (lighter) |
| Regressor | Full model | Simplified MLP |

---

## 📁 Project Structure

```
project_computer_vision/
├── src/
│   ├── models/
│   │   ├── clip_wrapper.py          # CLIP interface
│   │   ├── class_prototype.py       # Text → Prototype
│   │   ├── region_proposal.py       # Selective Search
│   │   ├── patch_encoder.py         # Patch → Features
│   │   ├── exemplar_regressor.py    # Suitability scoring
│   │   ├── exemplar_selector.py     # NMS + Top-K
│   │   └── density_counter.py       # Counting
│   ├── data/                        # Dataset loaders
│   └── evaluation/                  # Metrics
├── train.py                         # Train regressor
├── test.py                          # Evaluate
├── demo.py                          # Demo
└── configs/zsc_config.yaml          # Configuration
```

---

## 💡 Advantages

✅ **No exemplar annotation needed** - Chỉ cần class name  
✅ **Automatic exemplar selection** - Learned từ data  
✅ **Transferable** - Có thể chuyển sang objects khác  
✅ **Based on SOTA paper** - CVPR 2023  

---

## 🚀 Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Train (10-15 min)
python train.py

# 3. Demo
python demo.py --image your_image.png --show

# 4. Evaluate
python test.py --dataset carpk
```

---

**Xem `PAPER_ARCHITECTURE.md` để hiểu chi tiết paper approach!** 📖
