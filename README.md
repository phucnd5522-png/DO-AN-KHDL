## Phát hiện Gian lận Giao dịch Tài chính (PaySim Dataset)

### 1. Tổng quan dự án

Dự án xây dựng quy trình phân tích dữ liệu (EDA), tiền xử lý và huấn luyện mô hình Machine Learning nhằm phát hiện các giao dịch gian lận trên bộ dữ liệu mô phỏng giao dịch tiền di động **PaySim** (`PS_20174392719_1491204439457_log.csv`).

Luồng công việc được tổ chức theo hai phần:

* **Khám phá & trực quan hóa (`notebook/eda_data.ipynb`):** Phân tích tổng quan dữ liệu, kiểm tra giá trị thiếu/trùng lặp, khám phá phân bố số tiền (`amount`), loại giao dịch (`type`), diễn biến theo thời gian (`step` và `hour_of_day`), phân tích đặc trưng sai số số dư và trực quan hóa so sánh kết quả giữa các cấu hình mô hình.

* **Pipeline mã nguồn mô-đun hóa (`src/`):** Chuẩn hóa quy trình từ xử lý dữ liệu, huấn luyện mô hình đến đánh giá và xuất kết quả tự động, phục vụ tính tái lập và mở rộng.

### 2. Cơ chế dự đoán sau giao dịch & Ý nghĩa của 2 cột đặc trưng mới

Trong bài toán này, mô hình thực hiện **dự đoán sau khi giao dịch được thực hiện** (post-execution / hậu kiểm giao dịch), khi hệ thống đã ghi nhận đầy đủ số dư trước và sau giao dịch của tài khoản nguồn (`oldbalanceOrg`, `newbalanceOrig`) cũng như tài khoản đích (`oldbalanceDest`, `newbalanceDest`).

Chính vì dự đoán **sau khi giao dịch được thực hiện** nên mới có thể tính toán và tạo thêm **2 cột đặc trưng sai số số dư (`errorBalanceOrig` và `errorBalanceDest`)**:

* **`errorBalanceOrig`:** Đo lường mức độ chênh lệch số dư của tài khoản nguồn trước và sau giao dịch so với giá trị giao dịch (`amount`). Ở các giao dịch thông thường, biến động số dư nguồn thường tuân theo quy luật trừ tiền tương ứng; ngược lại, ở nhiều ca gian lận, số dư nguồn bị rút cạn hoặc cập nhật bất thường tạo ra sai số rõ rệt.

* **`errorBalanceDest`:** Đo lường mức độ chênh lệch số dư của tài khoản đích trước và sau giao dịch so với số tiền chuyển đến (`amount`), giúp bắt các trường hợp số dư đích không tăng tương ứng hoặc biến động lệch chuẩn sau giao dịch.

> **Lưu ý về phạm vi áp dụng:** Việc dùng số dư sau giao dịch đồng nghĩa với việc các đặc trưng này phù hợp cho kịch bản **phát hiện, cảnh báo hoặc rà soát giao dịch ngay sau khi phát sinh/ghi sổ**, thay vì chặn trước khi giao dịch hoàn tất khi chưa có số dư cuối kỳ.

### 3. Các bước tiền xử lý và chia dữ liệu chính

1. **Lọc loại giao dịch:** Khám phá trên `type` cho thấy gian lận chỉ xuất hiện ở `TRANSFER` và `CASH_OUT` (không xuất hiện ở `PAYMENT`, `CASH_IN`, `DEBIT`), nên lọc giữ lại hai nhóm này để giảm nhiễu nhưng vẫn bảo toàn toàn bộ ca gian lận.

2. **Loại bỏ cột không phù hợp:** Bỏ các cột định danh (`nameOrig`, `nameDest`) và cột cờ quy tắc gốc (`isFlaggedFraud`) tránh gây nhiễu cho mô hình học máy.

3. **Kỹ thuật đặc trưng (Feature Engineering):**

   * Tạo `errorBalanceOrig` và `errorBalanceDest` (dựa trên trạng thái số dư sau khi giao dịch được thực hiện).

   * Tạo `hour_of_day = step % 24` để mô hình nắm bắt chu kỳ khung giờ trong ngày.

4. **Chia tập Train / Test theo thời gian:** Sắp xếp theo `step` và chia theo mốc thời gian (`cut_step = 354`, tỷ lệ 80/20) thay vì chia ngẫu nhiên, giúp tránh rò rỉ thông tin tương lai (look-ahead bias) và đánh giá sát hơn trên dữ liệu giai đoạn sau.

5. **Chuẩn hóa trong pipeline `src/`:** Các cột số được xử lý qua `ColumnTransformer` (kết hợp `SimpleImputer` và `StandardScaler` trong `src/preprocessing.py`) nhằm đồng bộ luồng dữ liệu đầu vào của pipeline mô-đun.

### 4. Phương pháp xử lý mất cân bằng & Mô hình thử nghiệm

Do lớp gian lận (`isFraud = 1`) chiếm tỷ trọng rất nhỏ so với giao dịch bình thường (`isFraud = 0`), dự án đối chiếu **2 cách xử lý mất cân bằng dữ liệu** trên **2 mô hình Gradient Boosting** (**XGBoost** và **LightGBM**):

* **Class Weight (`scale_pos_weight`):** Điều chỉnh trọng số lớp thiểu số ngay ở cấp độ thuật toán trên tập train gốc.

* **Random Under-Sampling (`RUS`):** Giảm bớt mẫu lớp đa số trên tập train theo tỷ lệ thiết lập trước khi huấn luyện, đánh giá trên tập test giữ nguyên phân phối thực tế.

Các mô hình được đánh giá bằng `Precision`, `Recall`, `F1-Score` (ưu tiên lớp gian lận `Lớp 1`), `ROC-AUC` và đặc biệt là `PR-AUC` (phù hợp với bài toán mất cân bằng nặng).

### 5. Cấu trúc thư mục dự án

```
├── data/
│   ├── raw/                  # Dữ liệu gốc PaySim (.csv)
│   └── processed/            # Dữ liệu đã làm sạch / đã qua tiền xử lý (.csv, .npz, .joblib)
├── models/                   # Các mô hình đã huấn luyện lưu dạng .pkl / .joblib
├── notebook/
│   └── eda_data.ipynb        # Sổ tay EDA, trực quan hóa dữ liệu và biểu đồ so sánh mô hình
├── results/
│   ├── figures/              # Các biểu đồ xuất ra (.png) phục vụ báo cáo / slide
│   └── tables/               # Bảng tổng hợp kết quả đánh giá (model_comparison.csv)
├── src/
│   ├── config.py             # Quản lý đường dẫn và cấu hình chung
│   ├── preprocessing.py      # Tiền xử lý, tạo đặc trưng, chia dữ liệu theo thời gian & lưu artifact
│   ├── models.py             # Huấn luyện XGBoost / LightGBM với Class Weight và RUS
│   └── evaluation.py         # Đánh giá mô hình, xuất bảng CSV và lưu biểu đồ
└── README.md
```

### 6. Hướng dẫn chạy pipeline

Mở terminal tại thư mục gốc của dự án (kích hoạt đúng môi trường Python của dự án) và chạy lần lượt các module:

```
python -m src.preprocessing
python -m src.models
python -m src.evaluation
```
```
app
python -m streamlit run APP/app.py
```
Sau khi chạy xong:

* Các file mô hình sẽ được cập nhật trong `models/`.

* Bảng so sánh tổng hợp nằm tại `results/tables/model_comparison.csv`.

* Các biểu đồ đánh giá và EDA nằm tại `results/figures/`.

* Bạn có thể mở `notebook/eda_data.ipynb` và chạy các cell trực quan hóa / so sánh mô hình để xem và lưu thêm biểu đồ tổng hợp.
