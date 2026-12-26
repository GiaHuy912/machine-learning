# BÁO CÁO BÀI TẬP LỚN MÔN HỌC MÁY (MACHINE LEARNING)
## Đề tài: Xây dựng hệ thống dự đoán kết quả trận đấu UFC bằng các mô hình học máy

**Họ và tên:** `[Điền họ tên]`  
**MSSV:** `[Điền MSSV]`  
**Lớp / Học phần:** `[Điền lớp / mã học phần]`  
**Giảng viên hướng dẫn:** `[Điền tên GV]`

---

## 1. Giới thiệu & Đặt bài toán
- **Mục tiêu:** Xây dựng mô hình học có giám sát (Supervised Learning – Binary Classification) dự đoán kết quả trận đấu UFC (xác suất võ sĩ A thắng võ sĩ B) chỉ dựa trên **dữ liệu lịch sử có trước khi trận đấu diễn ra**.
- **Đầu ra:** Cặp xác suất đối xứng `P(A thắng B)` và `P(B thắng A)` thỏa mãn `P(A thắng B) + P(B thắng A) = 1.0`.
- **Liên hệ trực tiếp với nội dung môn học:**

| Chương trong đề cương | Nội dung áp dụng trong bài |
|---|---|
| Chapter 2.2 – Overfitting | Chia tập theo thời gian, giới hạn `max_depth`, `min_samples_leaf`, regularization (`C`, `l2_regularization`) |
| Chapter 3.1 – Gradient Descent | Nguyên lý tối ưu hóa hàm mất mát trong Logistic Regression & Gradient Boosting |
| Chapter 4.1 – ID3 | `DecisionTreeClassifier(criterion="entropy")` |
| Chapter 4.2 – CART | `DecisionTreeClassifier(criterion="gini")` |
| Chapter 5.1 – Logistic Regression | `LogisticRegression` (kết hợp `StandardScaler`) |
| Chapter 5.2 – SVM | `SVC(kernel="rbf", probability=True)` (kết hợp `StandardScaler`) |
| Chapter 7 – Ensemble Learning | `RandomForest` (Bagging), `GradientBoosting` & `HistGradientBoosting` (Boosting) |
| Chapter 8 – Evaluation | Accuracy, ROC-AUC, Log Loss, F1-score, Đường cong ROC, Ma trận nhầm lẫn (Confusion Matrix) |

---

## 2. Dữ liệu & Khám phá dữ liệu (EDA)
Nguồn dữ liệu: Lịch sử các sự kiện UFC từ `ufcstats.com` (cập nhật qua bộ dataset mở `Greco1899/scrape_ufc_stats` đến ngày **12/12/2026**):

| Tệp dữ liệu | Nội dung chính |
|---|---|
| `ufc_event_details.csv` | Tên sự kiện, ngày diễn ra, địa điểm |
| `ufc_fight_details.csv` | Liên kết sự kiện – trận đấu – URL |
| `ufc_fight_results.csv` | Kết quả (`W/L`, `L/W`, `D/D`, `NC/NC`), hạng cân, phương thức thắng, hiệp/thời gian |
| `ufc_fight_stats.csv` | Thống kê từng hiệp: `KD`, `SIG.STR.`, `TOTAL STR.`, `TD`, `SUB.ATT`, `REV.`, `CTRL` |
| `ufc_fighter_tott.csv` | Thể chất võ sĩ: chiều cao, cân nặng, sải tay, thế đứng, ngày sinh |

### Thống kê sau khi làm sạch & ghép bảng
- Tổng số trận đấu đã ghép (sau khi loại trùng `URL`): **9.050 trận** (`1993-11-12` → `2026-12-12`).
- Trận có phân định thắng/thua (`W/L` hoặc `L/W`): **8.890 trận**.
- Trận hòa / No Contest (`D/D`, `NC/NC`): **158 trận** (không tạo nhãn thắng/thua nhưng vẫn cập nhật số trận tích lũy).
- Tổng số hồ sơ võ sĩ: **2.796 võ sĩ**.
- **Vấn đề dữ liệu đã xử lý:**
  1. **Dữ liệu thiếu (Missing values):** Loại bỏ 42 dòng `NaN` (không có tên võ sĩ/hiệp) của 21 trận UFC đời đầu.
  2. **Trùng lặp khóa:** Loại bỏ cặp trùng `(EVENT, BOUT)` (*Kazushi Sakuraba vs. Marcus Silveira*) và các dòng trùng `URL` khi ghép `ufc_fight_details.csv` với `ufc_fight_results.csv`.
  3. **Thiên lệch vị trí (Positional Bias):** Trên nguồn gốc `ufcstats.com`, võ sĩ thắng thường được xếp trước (`W/L` chiếm ~62.7% = 5.675 trận, `L/W` chỉ ~35.5% = 3.217 trận). Nếu không xử lý, mô hình sẽ học vẹt việc dự đoán võ sĩ đứng đầu thắng.

![Tổng quan EDA và phân bố nhãn OUTCOME thô](models/eda_overview.png)

---

## 3. Tiền xử lý, Quy trình thực hiện & Các phép tính chi tiết
Triển khai trong [preprocessing/build_dataset.py](preprocessing/build_dataset.py).

### 3.1. Quy trình thực hiện tổng thể (Pipeline 5 bước)
1. **Bước 1 – Thu thập & Làm sạch (`check_data/merge_data.py`):** Đọc 6 file CSV, chuẩn hóa chuỗi ký tự (xóa khoảng trắng thừa ở `EVENT`, `BOUT`, `URL`), loại bỏ các dòng trùng `URL`, nối `ufc_fight_details.csv` với `ufc_fight_results.csv` theo `URL` → tạo `ufc_fights_merged.csv` (9.050 trận).
2. **Bước 2 – Sắp xếp theo thời gian & Tổng hợp thống kê từng hiệp:** Nối ngày thi đấu (`DATE`) từ `ufc_event_details.csv`, loại bỏ 42 dòng `NaN` của 21 trận đời đầu và cặp trận trùng `(EVENT, BOUT)`, rồi cộng gộp (`groupby.sum`) số liệu theo `(EVENT, BOUT, FIGHTER)`.
3. **Bước 3 – Trích xuất đặc trưng trước trận (`Zero Data Leakage`):**
   - Duyệt lần lượt từng sự kiện (`EVENT`) theo thứ tự ngày tăng dần (`1993-11-12` → `2026-12-12`).
   - Tại mỗi sự kiện, **chụp snapshot** toàn bộ chỉ số lịch sử hiện có của 2 võ sĩ **trước khi** cập nhật kết quả sự kiện đó.
   - Chỉ sau khi chụp xong cả sự kiện mới cộng dồn thắng/thua, chuỗi thắng, thống kê đòn đánh/vật và ngày thi đấu gần nhất vào hồ sơ võ sĩ.
4. **Bước 4 – Nhân đôi đối xứng (`Symmetrization`):**
   - Mỗi trận quyết định `(A, B)` có nhãn `y ∈ {0, 1}` được sinh thành 2 dòng: `(A, B) → y` và `(B, A) → 1 - y`.
   - Bộ dữ liệu ML cuối cùng gồm **17.780 dòng**, nhãn cân bằng tuyệt đối **8.890 (50%) lớp 1 / 8.890 (50%) lớp 0**.
5. **Bước 5 – Huấn luyện, đánh giá & triển khai:** Chia tập theo thời gian (`< 2023-01-01` / `≥ 2023-01-01`), chạy `Pipeline` gồm `SimpleImputer` → (`StandardScaler`) → mô hình, chọn mô hình tốt nhất lưu ra `models/best_model.joblib` và phục vụ dự đoán qua `models/predict.py` và `app/app.py`.

### 3.2. Công thức tính các chỉ số & đặc trưng (Feature Engineering)
- **Chuyển đổi dữ liệu thô:**
  - Chiều cao (`HEIGHT`, ví dụ `5' 11"`): $\text{height\_in} = \text{feet} \times 12 + \text{inches}$
  - Thời gian kiểm soát (`CTRL`, ví dụ `2:23`): $\text{ctrl\_sec} = \text{phút} \times 60 + \text{giây}$
  - Thời lượng trận đấu (phút, với $r$ là hiệp kết thúc):
    $$T_{\text{phút}} = \frac{(r - 1) \times 300 + \min(\text{sec\_in\_round},\, 300)}{60}$$
  - Tuổi võ sĩ tại ngày thi đấu: $\text{age} = (\text{DATE}_{\text{fight}} - \text{DOB}) / 365.25$
- **Các chỉ số tích lũy trước trận của mỗi võ sĩ** (với $M = \sum T_{\text{phút}}$ là tổng số phút đã có thống kê, $N$ là tổng số trận đã có thống kê):
  - Tỷ lệ thắng: $\text{win\_rate} = \dfrac{W}{W + L}$
  - Tỷ lệ kết thúc sớm: $\text{finish\_rate} = \dfrac{W_{\text{KO}} + W_{\text{Sub}}}{W}$
  - Đòn hiệu quả tung ra / phút: $\text{sig\_str\_pm} = \dfrac{\sum \text{sig\_landed}}{M}$
  - Đòn hiệu quả bị trúng / phút: $\text{sig\_str\_abs\_pm} = \dfrac{\sum \text{opp\_sig\_landed}}{M}$
  - Độ chính xác đòn đánh: $\text{sig\_str\_acc} = \dfrac{\sum \text{sig\_landed}}{\sum \text{sig\_att}}$
  - Phòng thủ đòn đánh: $\text{sig\_str\_def} = 1 - \dfrac{\sum \text{opp\_sig\_landed}}{\sum \text{opp\_sig\_att}}$
  - Takedown mỗi trận: $\text{td\_pf} = \dfrac{\sum \text{td\_landed}}{N}$
  - Độ chính xác Takedown: $\text{td\_acc} = \dfrac{\sum \text{td\_landed}}{\sum \text{td\_att}}$
  - Chống Takedown: $\text{td\_def} = 1 - \dfrac{\sum \text{opp\_td\_landed}}{\sum \text{opp\_td\_att}}$
  - Thời gian kiểm soát / phút: $\text{ctrl\_sec\_pm} = \dfrac{\sum \text{ctrl\_sec}}{M}$
  - Phong độ **3 trận gần nhất** (`recent_*`): trung bình trượt trên `deque(maxlen=3)` của các trận gần nhất trước đó.
- **Tạo vector đầu vào từ 2 võ sĩ A và B:**
  $$\text{diff\_}x = x_A - x_B$$
  - Tổng cộng **37 đặc trưng**:
    - **32 đặc trưng chênh lệch (`diff_*`):**
      - *Thể chất (4):* `age`, `height_in`, `reach_in`, `weight_lbs`.
      - *Thành tích & phong độ (8):* `fights`, `wins`, `losses`, `win_rate`, `win_streak`, `lose_streak`, `recent_win_rate`, `days_since_last`.
      - *Phong cách kết thúc (4):* `ko_rate`, `sub_rate`, `finish_rate`, `avg_fight_min`.
      - *Đánh đứng – Striking (8):* `sig_str_pm`, `sig_str_abs_pm`, `sig_str_acc`, `sig_str_def`, `total_str_pm`, `kd_pf`, `recent_sig_pm`, `recent_sig_abs_pm`.
      - *Vật & kiểm soát – Grappling (8):* `td_pf`, `td_acc`, `td_def`, `sub_att_pf`, `rev_pf`, `ctrl_sec_pm`, `recent_td_pf`, `recent_ctrl_pm`.
    - **5 đặc trưng ngữ cảnh:** `a_fights`, `b_fights`, `a_is_southpaw`, `b_is_southpaw`, `same_stance`.

### 3.3. Phép tính cốt lõi của các thuật toán đã dùng
1. **Chuẩn hóa dữ liệu (`StandardScaler` cho `LogisticRegression` và `SVM_RBF`):**
   $$x'_j = \frac{x_j - \mu_j}{\sigma_j}$$
   với $\mu_j, \sigma_j$ là trung bình và độ lệch chuẩn của đặc trưng thứ $j$ **chỉ tính trên tập train**.
2. **Cây quyết định `ID3` (Chapter 4.1):** Chọn thuộc tính tách nút tối đa hóa **Information Gain** dựa trên **Entropy**:
   $$H(S) = -\sum_{c \in \{0,1\}} p_c \log_2(p_c), \qquad \text{IG}(S, A) = H(S) - \sum_{v} \frac{|S_v|}{|S|} H(S_v)$$
3. **Cây quyết định `CART` (Chapter 4.2):** Chọn ngưỡng tách nút tối thiểu hóa **Gini Impurity**:
   $$\text{Gini}(S) = 1 - \sum_{c \in \{0,1\}} p_c^2$$
4. **Logistic Regression (Chapter 5.1 & Gradient Descent 3.1):** Dự đoán xác suất qua hàm **Sigmoid** và tối ưu hàm **Binary Cross-Entropy (Log Loss)** có phạt L2:
   $$\hat{p} = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$$
   $$\mathcal{L}(w, b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\Big] + \frac{1}{2C}\|w\|_2^2$$
5. **SVM với nhân RBF (Chapter 5.2):** Tìm siêu phẳng có lề lớn nhất trong không gian đặc trưng biến đổi bởi nhân Gaussian **RBF**:
   $$K(x, x') = \exp\big(-\gamma \|x - x'\|^2\big), \qquad f(x) = \sum_{i} \alpha_i y_i K(x_i, x) + b$$
6. **Random Forest (Chapter 7 – Bagging):** Huấn luyện độc lập $B = 300$ cây quyết định trên các mẫu bootstrap và lấy trung bình xác suất:
   $$\hat{p}_{\text{RF}}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_b(x)$$
7. **Gradient Boosting (Chapter 7 – Boosting, mô hình tốt nhất):** Xây dựng tuần tự $M = 200$ cây nông (`max_depth=3`); ở bước $m$, cây $h_m(x)$ được huấn luyện để khớp **phần dư (gradient âm)** của hàm Log Loss:
   $$r_{im} = y_i - \sigma\big(F_{m-1}(x_i)\big), \qquad F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad \hat{p}(x) = \sigma\big(F_M(x)\big)$$
   với tốc độ học $\eta = 0.05$.

### 3.4. Công thức đánh giá mô hình & dự đoán đối xứng (Chapter 8)
- **Xác suất đối xứng cho cặp đấu (A, B):**
  $$P_{\text{sym}}(A \text{ thắng } B) = \frac{P(A, B) + \big(1 - P(B, A)\big)}{2}$$
  → Đảm bảo $P_{\text{sym}}(A \text{ thắng } B) + P_{\text{sym}}(B \text{ thắng } A) = 1.0$.
- **Các chỉ số đánh giá từ ma trận nhầm lẫn ($TP, TN, FP, FN$):**
  - $\text{Accuracy} = \dfrac{TP + TN}{TP + TN + FP + FN}$
  - $\text{Precision} = \dfrac{TP}{TP + FP}, \qquad \text{Recall} = \dfrac{TP}{TP + FN}, \qquad F_1 = \dfrac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
  - $\text{Log Loss} = -\dfrac{1}{n}\sum_{i=1}^{n}\big[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\big]$
  - **ROC-AUC:** Diện tích dưới đường cong giữa $\text{TPR} = \dfrac{TP}{TP + FN}$ và $\text{FPR} = \dfrac{FP}{FP + TN}$ khi quét ngưỡng phân loại từ $0$ đến $1$.

---

## 4. Thiết kế thực nghiệm & Phương pháp đánh giá
Triển khai trong [models/train.py](models/train.py):

- **Chia tập theo thời gian (Chronological Split):**
  - **Train (`< 2023-01-01`):** **6.821 trận** (**13.642 dòng**).
  - **Test (`≥ 2023-01-01`):** **2.069 trận** (**4.138 dòng**).
  - *Lý do:* Không dùng `train_test_split` ngẫu nhiên để tránh rò rỉ thông tin từ tương lai về quá khứ.
- **Tiền xử lý bên trong Pipeline (tránh data leakage khi fit):**
  - `SimpleImputer(strategy="median")` chỉ fit trên tập train.
  - `StandardScaler()` áp dụng cho `LogisticRegression` và `SVM_RBF` (các mô hình nhạy cảm với thang đo).
- **Dự đoán & đánh giá đối xứng:**
  - `P_sym(A thắng B) = 0.5 * (P(A, B) + (1 - P(B, A)))`.
  - Đo lường bằng 4 chỉ số chuẩn: **Accuracy**, **ROC-AUC**, **Log Loss**, **F1-score**.

---

## 5. Kết quả thực nghiệm & So sánh 7 mô hình

| Chương | Mô hình | Accuracy | ROC-AUC | Log Loss | F1-score |
|---|---|---:|---:|---:|---:|
| 4.1 | `DecisionTree_ID3` (entropy) | 0.5834 | 0.6147 | 0.6725 | 0.6226 |
| 4.2 | `DecisionTree_CART` (gini) | 0.5848 | 0.6243 | 0.6692 | 0.6254 |
| 5.1 | `LogisticRegression` | 0.6037 | 0.6531 | 0.6550 | 0.6407 |
| 5.2 | `SVM_RBF` | 0.6032 | 0.6390 | 0.6616 | 0.6441 |
| 7 | `RandomForest` (Bagging) | 0.6032 | 0.6518 | 0.6569 | 0.6398 |
| 7 | `HistGradientBoosting` (Boosting) | 0.6042 | 0.6484 | 0.6584 | 0.6358 |
| 7 | **`GradientBoosting` (Boosting – tốt nhất)** | **0.6129** | **0.6570** | **0.6530** | **0.6485** |

### Nhận xét kết quả
1. **Cây quyết định đơn lẻ (`ID3`, `CART`):** Độ chính xác ~58.3%–58.5% và AUC thấp nhất (~0.615–0.624) do dễ bị phương sai cao trên dữ liệu thể thao nhiều nhiễu. Trong đó `CART (gini)` nhỉnh hơn `ID3 (entropy)` một chút về ROC-AUC (`+0.0096`).
2. **Mô hình tuyến tính & Kernel (`LogisticRegression`, `SVM_RBF`):** Tăng rõ rệt lên ~60.3% Accuracy. `LogisticRegression` đặc biệt mạnh về xác suất (`LogLoss = 0.6550`, `ROC-AUC = 0.6531`), cho thấy phần lớn tín hiệu chênh lệch (`diff_*`) mang tính đơn điệu/gần tuyến tính.
3. **Học kết hợp (`Ensemble Learning`):** **`GradientBoosting`** đạt hiệu năng cao nhất trên **cả 4 thước đo** (`Accuracy = 0.6129`, `ROC-AUC = 0.6570`, `LogLoss = 0.6530`, `F1 = 0.6485`), cải thiện `+2.95%` Accuracy và `+0.0423` ROC-AUC so với `ID3` đơn lẻ.
4. **Ý nghĩa thực tế:** Trong bài toán dự đoán MMA/UFC không sử dụng tỷ lệ cược nhà cái và đã khử hoàn toàn data leakage, mức Accuracy ~61–62% và ROC-AUC ~0.66 là hợp lý vì tính bất định cao của môn đối kháng (chấn thương, cắt cân, đòn knock-out bất ngờ).

### Biểu đồ minh họa

![So sánh 7 mô hình học máy](models/model_comparison.png)

![Đường cong ROC của 7 mô hình](models/roc_curves.png)

![Ma trận nhầm lẫn của mô hình tốt nhất](models/confusion_matrix.png)

---

## 6. Phân tích đặc trưng quan trọng (Permutation Importance)
Top 10 đặc trưng có tác động lớn nhất tới ROC-AUC của mô hình `GradientBoosting`:

| Hạng | Đặc trưng | Mức giảm ROC-AUC | Ý nghĩa thực tế |
|---:|---|---:|---|
| 1 | `diff_age` | 0.08026 | Chênh lệch tuổi tác (yếu tố chi phối mạnh nhất trong UFC) |
| 2 | `diff_wins` | 0.00984 | Chênh lệch tổng số trận thắng |
| 3 | `diff_losses` | 0.00780 | Chênh lệch tổng số trận thua |
| 4 | `diff_td_pf` | 0.00707 | Chênh lệch số takedown trung bình mỗi trận |
| 5 | `diff_win_streak` | 0.00443 | Chênh lệch chuỗi thắng hiện tại |
| 6 | `diff_sig_str_acc` | 0.00385 | Chênh lệch độ chính xác đòn đánh |
| 7 | `diff_days_since_last` | 0.00332 | Thời gian nghỉ kể từ trận gần nhất |
| 8 | `diff_reach_in` | 0.00325 | Chênh lệch sải tay |
| 9 | `diff_recent_sig_abs_pm` | 0.00308 | Số đòn bị trúng mỗi phút trong 3 trận gần nhất |
| 10 | `diff_sig_str_abs_pm` | 0.00291 | Số đòn bị trúng mỗi phút toàn sự nghiệp |

![Top 15 đặc trưng quan trọng nhất](models/feature_importance.png)

---

## 7. Minh họa ứng dụng & Hướng dẫn chạy lại
### Demo dự đoán qua CLI ([models/predict.py](models/predict.py))
```text
========== DU DOAN (GradientBoosting) ==========
Islam Makhachev vs. Ilia Topuria
  Islam Makhachev          :  68.7%  (Record: 18-1, Reach: 70.0")
  Ilia Topuria             :  31.3%  (Record: 9-1, Reach: 69.0")
--> Du doan thang: Islam Makhachev (68.7%)
```

### Giao diện Web Demo ([app/app.py](app/app.py))
Ứng dụng web local cho phép tìm kiếm trong **2.796 võ sĩ**, so sánh chỉ số thể chất/striking/grappling và xem thanh xác suất chiến thắng đối xứng theo thời gian thực.

### Các lệnh tái lập toàn bộ kết quả
```powershell
python check_data/merge_data.py
python preprocessing/build_dataset.py
python models/train.py
python models/generate_report_plots.py
python app/app.py
```

---

## 8. Kết luận, Hạn chế & Hướng phát triển
- **Kết luận:** Hệ thống đã hoàn thiện đầy đủ quy trình Học máy từ làm sạch dữ liệu, trích xuất đặc trưng trước trận chống rò rỉ dữ liệu, cân bằng đối xứng, so sánh 7 mô hình bám sát các chương **ID3, CART, Logistic Regression, SVM, Ensemble Learning**, đánh giá bằng ROC/AUC/Confusion Matrix đến triển khai ứng dụng web demo.
- **Hạn chế:** Chưa có hệ số sức mạnh đối thủ (Elo/Glicko-2), chưa có dữ liệu tỷ lệ cược nhà cái và thông tin chấn thương/cắt cân trước trận.
- **Hướng phát triển:** Bổ sung hệ số Elo theo thời gian, thử nghiệm `PCA` (Chapter 6.2), tối ưu siêu tham số với `TimeSeriesSplit`, và thử nghiệm các thư viện boosting nâng cao (`XGBoost`, `LightGBM`).
