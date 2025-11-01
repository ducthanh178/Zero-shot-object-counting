# 🎓 TRAINING GUIDE - Exemplar Regressor

Hướng dẫn chi tiết về training regressor theo CVPR 2023 paper.

---

## 📋 OVERVIEW

### **Mục đích Training:**

Train một **MLP regressor** để predict "suitability" của mỗi patch:
- **Input**: CLIP patch features (512-dim) + prototype similarity (1-dim)
- **Output**: Suitability score [0, 1]
- **Label**: Computed từ IoU với ground truth boxes

### **Tại sao cần Training?**

Paper CVPR 2023 show rằng:
- ✅ Patches có IoU cao với GT → Good exemplars
- ✅ Có thể học relationship này
- ✅ Regressor generalize tốt sang test images

---

## 🔧 TRAINING PROCESS

### **Step 1: Data Preparation**

```python
For each training image:
  1. Generate ~200 region proposals (Selective Search)
  2. Encode mỗi proposal với CLIP → features
  3. Compute IoU với GT boxes → suitability label
  4. Store (features, label) pairs
```

**Kết quả:** ~18,000-20,000 training samples từ 100 images

### **Step 2: Model Architecture**

```
Input (513-dim)
    ↓
Linear(513 → 256) + ReLU + Dropout(0.3)
    ↓
Linear(256 → 128) + ReLU + Dropout(0.3)
    ↓
Linear(128 → 1) + Sigmoid
    ↓
Output: Suitability ∈ [0, 1]
```

### **Step 3: Training**

```
Loss: MSE(predicted_suitability, iou_label)
Optimizer: Adam(lr=0.001, weight_decay=0.0001)
Epochs: 50
Batch size: 64
Train/Val split: 90/10
```

---

## 💻 USAGE

### **Basic Training:**

```bash
python train.py
```

**Defaults:**
- 100 training images
- 200 proposals per image
- 50 epochs

### **Custom Training:**

```bash
python train.py \
    --num_train_images 200 \
    --proposals_per_image 300 \
    --config configs/zsc_config.yaml
```

---

## 📊 EXPECTED TRAINING OUTPUT

```
============================================================
  📊 PREPARING TRAINING DATA
============================================================

Using 100 training images

⚙️  Processing training images...
Processing: 100%|████████| 100/100 [08:23<00:00, 5.03s/it]

✓ Training data prepared:
  Total samples: 18,543
  Feature dim: 512
  Label distribution: min=0.000, max=0.892, mean=0.156

============================================================
  🎓 TRAINING REGRESSOR
============================================================

✓ Exemplar Regressor initialized

Training for 50 epochs...
Epoch [10/50] Train Loss: 0.0234, Val Loss: 0.0198
Epoch [20/50] Train Loss: 0.0156, Val Loss: 0.0142
Epoch [30/50] Train Loss: 0.0098, Val Loss: 0.0091
Epoch [40/50] Train Loss: 0.0067, Val Loss: 0.0065
Epoch [50/50] Train Loss: 0.0045, Val Loss: 0.0043

✓ Training complete! Best val loss: 0.0043
✓ Model saved to: checkpoints/regressor_best.pth
```

---

## 🎯 TUNING GUIDE

### **Parameters to Tune:**

#### **1. Number of Training Images**

```bash
# More images = better generalization
python train.py --num_train_images 200  # Better
python train.py --num_train_images 500  # Best (slow)
python train.py --num_train_images 50   # Faster (worse)
```

**Trade-off:**
- More images → Better model, longer training
- Fewer images → Faster, may overfit

#### **2. Proposals per Image**

```bash
python train.py --proposals_per_image 300  # More diversity
python train.py --proposals_per_image 100  # Faster
```

**Trade-off:**
- More proposals → More training data, better coverage
- Fewer proposals → Faster, less variety

#### **3. Model Architecture**

Edit `configs/zsc_config.yaml`:
```yaml
regressor:
  hidden_dims: [512, 256, 128]  # Deeper network
  # OR
  hidden_dims: [128, 64]        # Lighter network
  dropout: 0.5                  # More regularization
```

#### **4. Training Hyperparameters**

```yaml
regressor:
  learning_rate: 0.0005  # Lower for stability
  epochs: 100            # More epochs
  batch_size: 128        # Larger batch
```

---

## 📈 MONITORING TRAINING

### **Good Training Signs:**

✅ Train loss decreasing smoothly  
✅ Val loss following train loss  
✅ Final val loss < 0.01  
✅ R² score > 0.7  

### **Bad Training Signs:**

❌ Val loss not decreasing  
❌ Large gap: train loss << val loss (overfitting)  
❌ Loss oscillating wildly  
❌ R² score < 0.5  

### **If Overfitting:**

```yaml
regressor:
  dropout: 0.5          # Increase dropout
  weight_decay: 0.001   # Increase regularization
  hidden_dims: [128]    # Simpler model
```

### **If Underfitting:**

```yaml
regressor:
  hidden_dims: [512, 256, 128]  # Deeper model
  epochs: 100                   # More epochs
  learning_rate: 0.001          # Higher lr
```

---

## 🐛 COMMON ISSUES

### **Issue 1: Out of Memory**

```bash
# Reduce batch size
python train.py --proposals_per_image 100

# Or in config:
regressor:
  batch_size: 32  # Reduce from 64
```

### **Issue 2: Training too slow**

```bash
# Use fewer images
python train.py --num_train_images 50

# Or use CPU (slower but works)
# config: device: "cpu"
```

### **Issue 3: Poor validation loss**

```bash
# Train longer
python train.py --config configs/zsc_config.yaml

# Edit config: epochs: 100
```

---

## 💾 MODEL CHECKPOINTS

Training saves:
- `checkpoints/regressor_best.pth` - Best model (lowest val loss)

**To resume training:**
```python
# In train.py, add:
if Path('checkpoints/regressor_best.pth').exists():
    regressor.load('checkpoints/regressor_best.pth')
    # Continue training...
```

---

## 🧪 TESTING AFTER TRAINING

### **Quick Test:**

```bash
# Demo on một ảnh
python demo.py --image datasets/CARPK_devkit/data/Images/20160331_NTU_00011.png --show
```

### **Full Evaluation:**

```bash
# Evaluate trên test set
python test.py --dataset carpk
```

**Expected MAE:**
- With 50 images: ~12-15
- With 100 images: ~8-12
- With 200+ images: ~5-10

---

## 📚 UNDERSTANDING SUITABILITY LABELS

### **Suitability = IoU với GT boxes**

```python
# Example:
Proposal overlaps GT box 80% → Suitability = 0.80 → Good exemplar!
Proposal overlaps GT box 30% → Suitability = 0.30 → Poor exemplar
Proposal no overlap        → Suitability = 0.00 → Bad exemplar
```

### **Distribution:**

Typical training data distribution:
- **Suitability 0.0-0.3:** ~70% (background, partial objects)
- **Suitability 0.3-0.7:** ~20% (decent matches)
- **Suitability 0.7-1.0:** ~10% (excellent exemplars)

Imbalanced! Regressor learns to find rare good exemplars.

---

## 🎯 ADVANCED TIPS

### **1. Data Augmentation**

Trong training, có thể thêm:
- Random crop variations
- Color jittering
- Rotation (small angles)

### **2. Hard Negative Mining**

Focus on hard examples:
```python
# Trong training loop, up-weight:
# - Proposals với suitability ~0.5 (boundary cases)
# - False positives (high CLIP sim, low IoU)
```

### **3. Multi-task Learning**

Train thêm auxiliary task:
```python
# Predict cả:
# - Suitability score
# - Object/background classification
# - Bounding box regression
```

---

## ✅ CHECKLIST

Training complete khi:
- [ ] `checkpoints/regressor_best.pth` exists
- [ ] Val loss < 0.01
- [ ] Demo cho kết quả reasonable
- [ ] Test MAE < 15

---

**Training successful = Foundation cho accurate counting! 🎉**

