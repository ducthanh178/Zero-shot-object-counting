# ✅ CHECKLIST NHANH - Zero-Shot Car Counting

In file này ra và check từng mục khi hoàn thành!

---

## 📝 SETUP (Chỉ làm 1 lần)

### Cài đặt cơ bản
- [ ] Python 3.7+ đã cài đặt (`python --version`)
- [ ] Đã mở terminal/cmd
- [ ] Đã cd đến thư mục project
- [ ] Tạo virtual environment (`python -m venv venv`)
- [ ] Activate venv:
  - Windows: `venv\Scripts\activate`
  - Mac/Linux: `source venv/bin/activate`
- [ ] Upgrade pip (`python -m pip install --upgrade pip`)

### Cài đặt packages
- [ ] Cài PyTorch:
  - GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
  - CPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
- [ ] Cài dependencies: `pip install -r requirements.txt`
- [ ] Chạy test: `python test_installation.py` → Tất cả ✅

---

## 🎯 DEMO (Test nhanh - 2 phút)

```bash
python demo.py --image datasets\CARPK_devkit\data\Images\20160331_NTU_00001.png --output demo_result.png --show
```

- [ ] Lệnh chạy thành công
- [ ] Thấy "✅ Result: Found XX cars!"
- [ ] File `demo_result.png` được tạo
- [ ] Mở file thấy heatmap đẹp

---

## 🧪 QUICK TEST (Test 5 ảnh - 3 phút)

```bash
python example_quick_test.py
```

- [ ] Lệnh chạy thành công
- [ ] Thấy kết quả 5 samples
- [ ] MAE < 5 (acceptable)
- [ ] Hiểu được predictions vs ground truth

---

## 🔬 EVALUATION ĐẦY ĐỦ (10-60 phút)

### CARPK Dataset (460 ảnh)

```bash
python evaluate.py --dataset carpk --visualize --save_predictions
```

- [ ] Lệnh chạy hoàn tất (đợi 5-60 phút)
- [ ] Thấy "✅ Evaluation complete!"
- [ ] Có thư mục `results/visualizations/carpk/`
- [ ] Có file `results/evaluation_summary.json`
- [ ] Có file `results/predictions/carpk_predictions.json`

### PUCPR+ Dataset (25 ảnh test)

```bash
python evaluate.py --dataset pucpr --visualize
```

- [ ] Lệnh chạy hoàn tất
- [ ] Thấy weather analysis (Sunny/Rainy/Cloudy)
- [ ] Có file `weather_comparison.png`

### Cả hai datasets

```bash
python evaluate.py --dataset both --visualize
```

- [ ] Cả CARPK và PUCPR+ được evaluate
- [ ] Có results cho cả 2

---

## 📊 XEM KẾT QUẢ

### Visualizations
- [ ] Mở `results/visualizations/carpk/`
- [ ] Xem `predictions_vs_gt.png` - Scatter plot
- [ ] Xem `error_distribution.png` - Histogram
- [ ] Xem các `sample_*.png` - Heatmaps
- [ ] Nếu có PUCPR+: xem `weather_comparison.png`

### Metrics JSON
- [ ] Mở `results/evaluation_summary.json`
- [ ] Đọc MAE, RMSE
- [ ] Đọc Accuracy within K
- [ ] Note lại kết quả cho báo cáo

### Predictions JSON
- [ ] Mở `results/predictions/carpk_predictions.json`
- [ ] Xem chi tiết từng ảnh
- [ ] Identify images với error cao nhất

---

## 🎨 THỬ STRATEGIES KHÁC

- [ ] Density (mặc định): `--strategy density`
- [ ] Peak Detection: `--strategy peak_detection`
- [ ] Patch-based: `--strategy patch_based`
- [ ] Adaptive: `--strategy adaptive`

**So sánh MAE của các strategies:**
- Density: ___.___ 
- Peak Detection: ___.___
- Patch-based: ___.___
- Adaptive: ___.___

---

## 🔧 TUNING (Optional)

- [ ] Mở `configs/default_config.yaml`
- [ ] Thử thay đổi `threshold`: 0.20, 0.25, 0.30
- [ ] Thử thay đổi `gaussian_sigma`: 1.0, 2.0, 3.0
- [ ] Chạy lại evaluate và so sánh kết quả

**Kết quả tuning:**
- threshold = 0.25, sigma = 2.0 → MAE: ___.___
- threshold = 0.30, sigma = 2.0 → MAE: ___.___
- threshold = 0.25, sigma = 3.0 → MAE: ___.___

---

## 📝 VIẾT BÁO CÁO

- [ ] Screenshot terminal output
- [ ] Copy visualizations vào report
- [ ] Ghi lại metrics (MAE, RMSE, Accuracy)
- [ ] So sánh strategies
- [ ] Phân tích weather impact (nếu có)
- [ ] Discuss strengths & limitations
- [ ] Future work suggestions

---

## ❓ TROUBLESHOOTING

Nếu gặp lỗi, check:

### "CUDA out of memory"
- [ ] Đổi `device: "cpu"` trong config
- [ ] Hoặc giảm `max_size: 512`

### "No module named ..."
- [ ] `pip install <module_name>`
- [ ] Hoặc `pip install -r requirements.txt` lại

### Kết quả không chính xác
- [ ] Tune threshold trong config
- [ ] Thử strategy khác
- [ ] Check ảnh input quality

### Chạy quá chậm
- [ ] Dùng GPU nếu có
- [ ] Giảm num_samples
- [ ] Dùng density strategy

---

## 🎯 MỤC TIÊU CUỐI CÙNG

**Để hoàn thành đề tài, bạn cần:**

- [x] Hiểu được zero-shot counting concept
- [x] Chạy được hệ thống thành công
- [x] Có metrics trên 2 datasets
- [x] Có visualizations
- [x] So sánh strategies
- [x] Phân tích weather impact
- [x] Viết được báo cáo với kết quả cụ thể

---

## 📚 TÀI LIỆU ĐÃ ĐỌC

- [ ] HUONG_DAN_CHAY.md (file hướng dẫn chính)
- [ ] README.md (tổng quan)
- [ ] QUICKSTART.md (quick reference)
- [ ] STRATEGIES.md (hiểu strategies)
- [ ] INSTALLATION.md (nếu có lỗi)

---

## ✨ HOÀN THÀNH!

**Nếu tất cả các mục trên đều ✅:**

🎉 **CHÚC MỪNG!** Bạn đã:
- ✅ Setup xong hệ thống
- ✅ Chạy được tất cả experiments
- ✅ Có đủ kết quả cho báo cáo
- ✅ Hiểu được cách hoạt động của hệ thống

**Bây giờ bạn có thể:**
- Viết báo cáo
- Chuẩn bị presentation
- Submit đề tài

---

**Date completed:** _______________

**Notes:** 
_____________________________________
_____________________________________
_____________________________________

---

**Print checklist này và check từng mục! 📋✅**

