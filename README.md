# Dự đoán bệnh tim với Machine Learning

Dự án này phân tích bộ dữ liệu `heart_2020_cleaned.csv` và xây dựng các mô hình học máy để dự đoán khả năng một người có mắc bệnh tim hay không dựa trên các thông tin sức khỏe, lối sống và nhân khẩu học.

Notebook chính: `ML2026.ipynb`

## Mục tiêu

- Khám phá và mô tả dữ liệu sức khỏe.
- Tiền xử lý dữ liệu: kiểm tra missing values, xóa dữ liệu trùng lặp, xử lý outlier, mã hóa biến phân loại.
- Trực quan hóa phân phối dữ liệu và tương quan giữa các đặc trưng.
- Chia dữ liệu train/test theo nhiều tỉ lệ: 80/20, 70/30, 60/40.
- Chuẩn hóa dữ liệu trước khi huấn luyện mô hình.
- Áp dụng giảm chiều bằng PCA và LDA.
- Huấn luyện và đánh giá các mô hình:
  - Gaussian Naive Bayes
  - Logistic Regression
- Đánh giá mô hình bằng Accuracy, Precision, Recall, F1-score, Confusion Matrix và ROC-AUC.

## Dữ liệu

File dữ liệu sử dụng trong dự án:

```text
heart_2020_cleaned.csv
```

Bộ dữ liệu có 319.795 dòng và 18 cột. Cột mục tiêu là:

```text
HeartDisease
```

Các nhóm đặc trưng chính:

- Chỉ số số học: `BMI`, `PhysicalHealth`, `MentalHealth`, `SleepTime`
- Biến Yes/No: `Smoking`, `AlcoholDrinking`, `Stroke`, `DiffWalking`, `PhysicalActivity`, `Asthma`, `KidneyDisease`, `SkinCancer`
- Biến phân loại: `Sex`, `AgeCategory`, `Race`, `Diabetic`, `GenHealth`

Dữ liệu bị mất cân bằng nhãn: lớp `No` chiếm đa số, lớp `Yes` chiếm tỉ lệ nhỏ hơn nhiều. Vì vậy khi đánh giá mô hình cần quan tâm thêm Precision, Recall, F1-score và ROC-AUC, không chỉ Accuracy.

## Cấu trúc thư mục

```text
PROJECTML/
├── ML2026.ipynb
├── heart_2020_cleaned.csv
├── requirements.txt
└── README.md
```

## Cài đặt

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo trên Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

Cài đặt thư viện từ `requirements.txt`:

```bash
pip install -r requirements.txt
```

Notebook cũng sử dụng `numpy`, `matplotlib`, `seaborn` và Jupyter. Nếu máy chưa có các thư viện này, cài thêm:

```bash
pip install numpy matplotlib seaborn notebook
```

## Cách chạy

Mở Jupyter Notebook:

```bash
jupyter notebook
```

Sau đó mở file:

```text
ML2026.ipynb
```

Chạy lần lượt các cell từ trên xuống dưới. Đảm bảo file `heart_2020_cleaned.csv` nằm cùng thư mục với notebook.

## Quy trình xử lý trong notebook

1. Đọc dữ liệu và xem thông tin tổng quan.
2. Kiểm tra missing values.
3. Xóa các dòng trùng lặp.
4. Trực quan hóa phân phối biến mục tiêu và các biến đầu vào.
5. Xử lý outlier bằng phương pháp capping theo phân vị 1% và 99%.
6. Mã hóa dữ liệu:
   - Yes/No sang 0/1
   - `Sex`, `AgeCategory`, `GenHealth` sang dạng số có thứ tự
   - `Race`, `Diabetic` bằng one-hot encoding
7. Vẽ heatmap tương quan.
8. Chia dữ liệu train/test theo các tỉ lệ 80/20, 70/30 và 60/40 với `stratify=y`.
9. Chuẩn hóa dữ liệu bằng `StandardScaler`.
10. Giảm chiều bằng PCA và LDA.
11. Huấn luyện GaussianNB và Logistic Regression.
12. So sánh kết quả bằng các chỉ số đánh giá.

## Ghi chú kết quả

- PCA cho thấy cần nhiều thành phần chính để giữ lại khoảng 90% thông tin, phản ánh dữ liệu có độ phức tạp tương đối cao.
- LDA giúp chiếu dữ liệu về không gian 1 chiều và tạo được sự tách biệt nhất định giữa hai lớp, nhưng vẫn có vùng chồng lấn.
- Logistic Regression với `class_weight='balanced'` phù hợp hơn trong bối cảnh dữ liệu mất cân bằng vì hỗ trợ cải thiện khả năng nhận diện lớp thiểu số.
- AUC khoảng 0.82 cho thấy mô hình có khả năng phân biệt hai lớp tốt hơn đáng kể so với đoán ngẫu nhiên, nhưng vẫn chưa đủ để dùng như một hệ thống chẩn đoán y tế độc lập.

## Lưu ý

Dự án này phục vụ mục đích học tập và thực hành Machine Learning. Kết quả dự đoán không thay thế cho tư vấn, chẩn đoán hoặc điều trị từ chuyên gia y tế.
