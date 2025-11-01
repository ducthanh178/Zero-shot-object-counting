# 📐 Architecture Design - CVPR 2023 Zero-Shot Counting

> Based on: **Zero-Shot Object Counting** (CVPR 2023)  
> Paper: https://github.com/cvlab-stonybrook/zero-shot-counting

---

## 🎯 Paper Overview

### **Key Innovation:**
Không cần exemplar annotations, chỉ cần **class name** (e.g., "car")

### **Main Idea:**
1. Dùng CLIP tạo **class prototype** từ class name
2. Dùng RPN tạo **candidate patches** (region proposals)
3. **Score patches** bằng learned regressor → chọn best exemplars
4. **Count** dựa trên similarity với exemplars

---

## 🏗️ Pipeline Architecture

```
Input: Image + Class Name ("car")
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 1: CLASS PROTOTYPE CONSTRUCTION          │
│  ─────────────────────────────────────────────  │
│  Class Name → CLIP Text Encoder → Text Features │
│  "car" → Prototype Vector                       │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 2: REGION PROPOSAL                       │
│  ─────────────────────────────────────────────  │
│  Image → RPN → Candidate Patches                │
│  (e.g., 500-1000 patches)                       │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 3: PATCH ENCODING                        │
│  ─────────────────────────────────────────────  │
│  Each Patch → CLIP Vision Encoder → Patch Feat. │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 4: EXEMPLAR SUITABILITY SCORING          │
│  ─────────────────────────────────────────────  │
│  Features → Regressor → Suitability Score       │
│  (Learned from training data)                   │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 5: EXEMPLAR SELECTION                    │
│  ─────────────────────────────────────────────  │
│  Top-K patches with highest scores              │
│  (e.g., K=3 exemplars)                          │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 6: DENSITY MAP GENERATION                │
│  ─────────────────────────────────────────────  │
│  Compare all image patches with exemplars       │
│  → Create density map                           │
└─────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────┐
│  STAGE 7: COUNTING                              │
│  ─────────────────────────────────────────────  │
│  Integrate density map → Final Count            │
└─────────────────────────────────────────────────┘
```

---

## 🔍 Key Components Detail

### **1. Class Prototype (CLIP Text Encoder)**

```python
class ClassPrototype:
    def __init__(self, clip_model):
        self.clip_model = clip_model
    
    def create_prototype(self, class_name):
        """Create prototype from class name."""
        text = f"a photo of a {class_name}"
        text_features = clip_model.encode_text(text)
        return text_features  # Class prototype vector
```

### **2. Region Proposal Network (RPN)**

Paper sử dụng **pre-trained RPN** (từ Faster R-CNN) để tạo proposals.

```python
class RegionProposalGenerator:
    def __init__(self, rpn_model):
        self.rpn = rpn_model  # Pre-trained RPN
    
    def generate_proposals(self, image):
        """Generate candidate patches."""
        boxes = self.rpn(image)  # [N, 4] bounding boxes
        return boxes  # Top 500-1000 proposals
```

**Alternatives nếu không có pre-trained RPN:**
- Selective Search
- Grid-based sampling với multiple scales
- EdgeBoxes

### **3. Patch Feature Extraction**

```python
class PatchEncoder:
    def __init__(self, clip_model):
        self.clip_model = clip_model
    
    def encode_patch(self, image, bbox):
        """Extract CLIP features from a patch."""
        patch = crop_image(image, bbox)
        patch_features = clip_model.encode_image(patch)
        return patch_features
```

### **4. Exemplar Suitability Regressor** ⭐ KEY COMPONENT

Paper train regressor để score mỗi patch:

```python
class ExemplarRegressor:
    def __init__(self):
        # Simple MLP: [CLIP_features] → [suitability_score]
        self.model = MLP(input_dim=512, hidden=256, output=1)
    
    def train(self, patch_features, suitability_labels):
        """Train regressor on labeled data."""
        # Suitability labels: how good each patch is as exemplar
        # Computed from IoU with ground truth boxes
        pass
    
    def score(self, patch_features):
        """Score patch suitability."""
        return self.model(patch_features)  # Higher = better exemplar
```

### **5. Exemplar Selection**

```python
def select_exemplars(patches, scores, k=3):
    """Select top-k patches as exemplars."""
    top_k_indices = np.argsort(scores)[-k:]
    exemplars = [patches[i] for i in top_k_indices]
    return exemplars
```

### **6. Similarity-based Counting**

```python
def count_with_exemplars(image, exemplars):
    """Count objects using exemplars."""
    # 1. Extract all patches from image
    all_patches = extract_dense_patches(image)
    
    # 2. Compute similarity with each exemplar
    similarities = []
    for patch in all_patches:
        max_sim = max([similarity(patch, ex) for ex in exemplars])
        similarities.append(max_sim)
    
    # 3. Create density map from similarities
    density_map = reshape_to_spatial(similarities)
    
    # 4. Integrate density map
    count = integrate_density(density_map)
    return count
```

---

## 📊 Implementation Plan

### **Phase 1: Core Components (Week 1)**
- [x] CLIP integration
- [ ] Class prototype builder
- [ ] Patch extraction utilities
- [ ] Feature extraction pipeline

### **Phase 2: Proposals & Scoring (Week 1-2)**
- [ ] Region proposal (simplified: selective search hoặc grid)
- [ ] Exemplar suitability regressor
- [ ] Training pipeline cho regressor

### **Phase 3: Counting (Week 2)**
- [ ] Exemplar selection
- [ ] Density map generation
- [ ] Final counting integration

### **Phase 4: Training & Evaluation (Week 2-3)**
- [ ] Train regressor trên CARPK train set
- [ ] Evaluate trên CARPK test set
- [ ] Evaluate trên PUCPR+ với weather analysis

---

## 🔧 Simplified Approach (Khả thi)

Vì không có access đến:
- FSC147 dataset (paper dùng để train)
- Pre-trained RPN từ paper

**Ta sẽ adapt:**

### **Adaptation 1: Region Proposals**
Thay RPN bằng:
- **Grid-based sampling**: Chia ảnh thành patches với multiple scales
- **Selective Search**: OpenCV implementation
- **Sliding window**: Với các sizes khác nhau

### **Adaptation 2: Regressor Training**
Train trên CARPK training set:
- Input: CLIP patch features
- Output: Suitability score (từ IoU với GT boxes)
- Architecture: Simple MLP

### **Adaptation 3: Exemplar Selection**
- Score tất cả candidate patches
- Chọn top-3 hoặc top-5 patches
- Dùng làm exemplars

---

## 📝 New File Structure

```
project_computer_vision/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── clip_wrapper.py          # CLIP model wrapper
│   │   ├── class_prototype.py       # Text → Prototype
│   │   ├── region_proposal.py       # RPN/Selective Search
│   │   ├── patch_encoder.py         # Patch → CLIP features
│   │   ├── exemplar_regressor.py    # Suitability scoring
│   │   ├── exemplar_selector.py     # Select best patches
│   │   └── density_counter.py       # Final counting
│   │
│   ├── data/
│   │   ├── dataset.py               # Keep existing loaders
│   │   └── patch_utils.py           # Patch extraction utilities
│   │
│   ├── training/
│   │   ├── train_regressor.py       # Train suitability regressor
│   │   └── prepare_training_data.py # Create training labels
│   │
│   └── evaluation/
│       ├── metrics.py               # Keep existing
│       └── visualizer.py            # Keep + enhance
│
├── train.py                         # Main training script
├── test.py                          # Main evaluation script
├── demo.py                          # Demo script (refactored)
└── configs/
    └── zsc_config.yaml              # New config
```

---

## 🎓 Training Data Preparation

**Challenge:** Paper train trên FSC147, ta chỉ có CARPK.

**Solution:** Tạo training data từ CARPK:

1. **For each training image:**
   - Extract candidate patches (grid-based)
   - Encode với CLIP
   - Compute suitability label:
     ```python
     suitability = max_IoU_with_any_GT_box
     ```
   - Patches có IoU cao = good exemplars

2. **Train regressor:**
   ```
   Input: CLIP patch features (512-dim)
   Output: Suitability score [0, 1]
   Loss: MSE or BCE
   ```

---

## 💡 Expected Improvements

| Metric | Old Approach | New Approach (Paper-based) |
|--------|-------------|---------------------------|
| **MAE** | ~15-20 | ~5-10 (expected) |
| **Accuracy** | Low | High |
| **Robustness** | Poor | Good |
| **Need Training** | No | Yes (regressor only) |

---

**Bắt đầu implement! 🚀**

