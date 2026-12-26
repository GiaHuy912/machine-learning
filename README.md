# UFC AI Predictor

Hệ thống dự đoán kết quả trận đấu UFC sử dụng lịch sử dữ liệu từ `ufcstats.com` (1994–2026).

## Cấu trúc project
- `preprocessing/build_dataset.py` — Làm sạch dữ liệu, ghép sự kiện/thể chất/thống kê theo **thứ tự thời gian**, tạo 37 đặc trưng **trước trận** (không data leakage) và cân bằng đối xứng cặp `(A, B)` / `(B, A)` để loại bỏ thiên lệch vị trí (`W/L` 64.4% vs `L/W` 35.6%).
- `models/train.py` — Huấn luyện và so sánh 4 mô hình (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `GradientBoosting`) trên tập chia theo thời gian (train `< 2023-01-01`, test `>= 2023-01-01`). Lưu mô hình tốt nhất (`best_model.joblib`), chỉ số (`model_metrics.json`) và biểu đồ (`model_comparison.png`, `feature_importance.png`).
- `models/predict.py` — Module & CLI dự đoán tỷ lệ thắng giữa 2 võ sĩ bất kỳ (có trung bình đối xứng để đảm bảo `P(A thắng B) + P(B thắng A) = 100%`).
- `app/app.py` — Giao diện web nhẹ (không cần cài thêm thư viện ngoài) để chọn võ sĩ và xem bảng so sánh chỉ số + xác suất thắng.

## Cách chạy

```powershell
# 1. Tiền xử lý & tạo dataset + hồ sơ võ sĩ
python preprocessing/build_dataset.py

# 2. Huấn luyện & đánh giá mô hình
python models/train.py

# 3. Dự đoán nhanh qua CLI
python models/predict.py "Islam Makhachev" "Ilia Topuria"

# 4. Mở giao diện web tại http://127.0.0.1:8000
python app/app.py
```

## Thư viện cần thiết
```
numpy
pandas
scikit-learn
joblib
matplotlib
```
