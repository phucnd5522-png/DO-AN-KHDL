# Phát hiện giao dịch gian lận trên bộ dữ liệu IEEE-CIS

Đồ án khoa học dữ liệu: xây dựng mô hình LightGBM chấm điểm rủi ro cho giao dịch trực tuyến, chọn ngưỡng cảnh báo theo số hồ sơ có thể xem xét mỗi ngày và giải thích giao dịch bị gắn cờ.

## 1. Bài toán

- **Đầu vào:** thông tin giao dịch và (nếu có) thông tin thiết bị, định danh.
- **Đầu ra:** điểm gian lận của từng giao dịch và kết luận “Nghi gian lận” hoặc “Bình thường”.
- **Khó khăn chính:** dữ liệu mất cân bằng mạnh, chỉ khoảng 3,5% giao dịch là gian lận. Vì vậy, độ chính xác tổng thể (accuracy) không phản ánh đúng chất lượng mô hình.
- **Câu hỏi nghiên cứu:** một mô hình chỉ dùng vài đặc trưng dễ giải thích kém mô hình dùng toàn bộ đặc trưng bao nhiêu?

## 2. Dữ liệu

Nguồn: cuộc thi [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) trên Kaggle.

| Thông tin | Giá trị |
|---|---|
| Số giao dịch có nhãn | 590.540 |
| Số giao dịch gian lận | 20.663 (3,499%) |
| Số cột sau khi ghép | 434 |
| Khóa ghép hai bảng | `TransactionID` |

Tỷ lệ gian lận theo loại sản phẩm (`ProductCD`), tính trên toàn bộ dữ liệu có nhãn:

| ProductCD | Số giao dịch | Số gian lận | Tỷ lệ gian lận |
|---|---|---|---|
| C | 68.519 | 8.008 | 11,69% |
| S | 11.628 | 686 | 5,90% |
| H | 33.024 | 1.574 | 4,77% |
| R | 37.699 | 1.426 | 3,78% |
| W | 439.670 | 8.969 | 2,04% |

Dữ liệu gốc không được lưu trong repository. Hãy tải từ Kaggle, tuân theo quy định của cuộc thi và đặt vào `data/raw/`:

```
data/raw/train_transaction.csv
data/raw/train_identity.csv
```

Hai file `test_*.csv` của Kaggle không có nhãn nên không dùng để đánh giá.

## 3. Phương pháp

### 3.1. Đặc trưng bổ sung

| Đặc trưng | Ý nghĩa |
|---|---|
| `transaction_day` | Ngày tương đối, tính từ `TransactionDT` |
| `transaction_hour` | Giờ tương đối trong ngày, không phải giờ đồng hồ thực |
| `card1_prior_txn_count` | Số giao dịch trước đó có cùng giá trị `card1` |
| `card1_prior_avg_amount` | Số tiền trung bình của các giao dịch trước đó |

Hai đặc trưng lịch sử chỉ dùng các giao dịch xảy ra **trước** giao dịch hiện tại, nhằm tránh rò rỉ thông tin từ tương lai. `card1` là mã đã ẩn danh, không chắc tương ứng với đúng một thẻ.

### 3.2. Chia dữ liệu theo thời gian

| Tập | Tỷ lệ | Số giao dịch | Số gian lận | Vai trò |
|---|---|---|---|---|
| Train | 60% đầu | 354.324 | 11.988 (3,38%) | Huấn luyện mô hình và bộ mã hóa |
| Validation | 20% tiếp theo | 118.108 | 4.611 (3,90%) | Dừng sớm và chọn ngưỡng |
| Test | 20% cuối | 118.108 | 4.064 (3,44%) | Đánh giá kết quả cuối cùng |

Chia theo thời gian mô phỏng việc dùng dữ liệu quá khứ để dự đoán tương lai.

### 3.3. Tiền xử lý và mô hình

- Cột phân loại được mã hóa bằng `OrdinalEncoder`, chỉ học trên tập train. Giá trị lạ nhận mã -1.
- Giá trị số bị thiếu được giữ nguyên để LightGBM tự xử lý.
- LightGBM: tối đa 1.000 cây, `learning_rate=0.05`, `max_depth=6`, `num_leaves=31`, dừng sớm sau 50 vòng không cải thiện PR-AUC trên validation.

| Mô hình | Số đặc trưng | Số cây sau dừng sớm |
|---|---|---|
| Full Features | 436 | 659 |
| Explainable Features | 6 | 99 |

Mô hình Explainable dùng: `TransactionAmt`, `ProductCD`, `transaction_day`, `transaction_hour`, `card1_prior_txn_count`, `card1_prior_avg_amount`.

### 3.4. Chọn ngưỡng cảnh báo

Giả định mỗi ngày chỉ xem xét được tối đa **100 giao dịch**. Ngưỡng được chọn trên validation sao cho không ngày nào vượt quá giới hạn này, sau đó giữ nguyên khi đánh giá trên test. Số cảnh báo thực tế ở giai đoạn khác có thể khác.

## 4. Kết quả trên tập test

| Chỉ số | Full Features | Explainable Features |
|---|---|---|
| ROC-AUC | 0,8875 | 0,7582 |
| PR-AUC | 0,4865 | 0,1265 |
| Ngưỡng cảnh báo | 0,6780 | 0,1968 |
| Precision (gian lận) | 0,8247 | 0,2174 |
| Recall (gian lận) | 0,2790 | 0,0942 |
| F1 (gian lận) | 0,4170 | 0,1315 |
| Số cảnh báo | 1.375 | 1.762 |
| Gian lận phát hiện được | 1.134 | 383 |
| Cảnh báo nhầm | 241 | 1.379 |
| Gian lận bị bỏ sót | 2.930 | 3.681 |

PR-AUC của một mô hình đoán ngẫu nhiên xấp xỉ tỷ lệ gian lận của tập test, khoảng 0,034.

![Đường cong Precision-Recall](results/figures/ieee_cis_pr_curve.png)

![Đường cong ROC](results/figures/ieee_cis_roc_curve.png)

### Nhận xét

- Mô hình Full có PR-AUC cao gấp khoảng 14 lần mức ngẫu nhiên. Ở ngưỡng đã chọn, khoảng 82% cảnh báo là đúng.
- Đổi lại, mô hình bỏ sót khoảng 72% giao dịch gian lận. Hạ ngưỡng sẽ bắt được nhiều hơn nhưng làm tăng số hồ sơ cần xem xét.
- Mô hình Explainable yếu hơn rõ rệt. Phần lớn khả năng dự đoán đến từ các đặc trưng ngoài danh sách 6 đặc trưng, trong đó có các đặc trưng đã ẩn danh.

## 5. Hạn chế

- Nhiều đặc trưng đã ẩn danh nên khó giải thích về mặt nghiệp vụ và khó tái tạo trong thực tế.
- Chỉ đánh giá trên một bộ dữ liệu và một lần chia theo thời gian.
- Giới hạn 100 cảnh báo/ngày là giả định, chưa dựa trên chi phí thực tế.
- Chưa mô phỏng độ trễ khi nhãn gian lận được xác nhận.
- Khi dự đoán, lịch sử `card1` chỉ được tính từ các giao dịch trong file tải lên. Nếu thiếu lịch sử trước đó, điểm số có thể khác so với lúc đánh giá.

## 6. Cài đặt và chạy

Chạy các lệnh từ thư mục gốc của dự án (Windows PowerShell):

```powershell
git clone -b Test-dataset https://github.com/phucnd5522-png/DO-AN-KHDL.git
cd DO-AN-KHDL
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sau khi đặt dữ liệu vào `data/raw/`:

```powershell
python -m src.preprocessing   # tiền xử lý và chia tập
python -m src.models          # huấn luyện và chọn ngưỡng
python -m src.evaluation      # bảng chỉ số và biểu đồ
python -m streamlit run APP/app.py
```

Kiểm thử:

```powershell
python -m unittest discover -s tests
```

## 7. Ứng dụng demo

| Trang | Nội dung |
|---|---|
| Giới thiệu | Tổng quan dự án |
| Khám phá dữ liệu | Thống kê và biểu đồ (cần có dữ liệu gốc) |
| Dự đoán | Tải file CSV, chấm điểm, chỉnh ngưỡng, xem giải thích và tải kết quả |
| Đánh giá mô hình | Bảng chỉ số và biểu đồ so sánh hai mô hình |

File tải lên ở trang Dự đoán cần có tối thiểu `TransactionID`, `TransactionDT`, `TransactionAmt` và `ProductCD`. File identity là tùy chọn. Thiếu nhiều cột vẫn chấm điểm được nhưng kết quả kém tin cậy.

Phần giải thích hiển thị các đặc trưng đóng góp nhiều nhất cho giao dịch bị gắn cờ có điểm cao nhất. Đây là ảnh hưởng lên điểm của mô hình, không phải bằng chứng nhân quả.

## 8. Cấu trúc thư mục

```
APP/app.py                 Ứng dụng Streamlit
data/raw/                  Dữ liệu gốc (không đưa lên Git)
data/processed/            Dữ liệu đã xử lý và bộ tiền xử lý
models/                    Hai mô hình và ngưỡng cảnh báo
notebook/eda_data.ipynb    Phân tích khám phá và mô hình Full
results/                   Bảng chỉ số và biểu đồ
src/                       config, preprocessing, models, evaluation
tests/                     Kiểm thử tự động
```